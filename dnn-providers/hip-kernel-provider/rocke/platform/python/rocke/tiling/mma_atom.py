# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compute atoms (A4): `MmaAtom`, `KPack` (AICK-3607, WP3) and `AccToOperand` (F8).

`MmaAtom` is one matrix instruction, resolved once through `TileMma`. A call emits one `mma` on raw
operand pieces. It does no layout work, so a hot loop pays nothing for it.

`KPack` joins or splits the operand pieces when the LDS read width and the atom operand width differ.
On gfx942 one 16-byte read feeds two 8-byte operands (f16 `16x16x16` and f8 `16x16x32`): the ratio is 2.
The K order that this split gives is `KPermutation.split_read`; `check_k_pack` (WP2) proves that A and B
use the same order.

`AccToOperand` feeds the f32 accumulators of one MMA as the B operand of the next MMA (attention: the
scores P of `S^T = K Q^T` become the B operand of `O^T = V^T P`). It finds, at build time, the register
of the same lane that holds each operand element, and refuses a plan that moves data across lanes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, List, Optional, Tuple

__all__ = ["MmaAtom", "KPack", "AccToOperand", "QkProduct"]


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


@dataclass(frozen=True)
class AccToOperand:
    """The accumulators of `src` (an `AccLayout`, f32) as the B operand of `dst`, with no lane move.

    The accumulator row is the K axis of `dst` and the accumulator column is its N axis. `tiles` is the
    number of `src` atoms along the rows (the attention key tiles of 32).

    **k_perm** maps the K index of an operand element inside one step to the accumulator row
    (host-side). `None` is the identity. The gfx950 attention kernel uses `_k_swap23_int`: its V reader
    reads the keys in the same permuted order, so the PV product does not change.
    """

    src: Any  # AccLayout with an encoding
    dst: MmaAtom
    tiles: int
    k_perm: Optional[Callable[[int], int]] = None

    def __post_init__(self) -> None:
        self.plan  # noqa: B018 -- derive once to refuse a cross-lane plan at build time

    @property
    def k(self) -> int:
        return self.dst.shape[2]

    @property
    def steps(self) -> int:
        """B operands (K steps of `dst`) that the accumulators fill."""
        rows = self.tiles * self.src.atom
        if rows % self.k:
            raise ValueError(
                f"{rows} accumulator rows are not whole K steps of {self.k}"
            )
        return rows // self.k

    @cached_property
    def plan(self) -> Tuple[Tuple[Tuple[int, int], ...], ...]:
        """Per step, per operand element: `(tile, register)` of the accumulator that holds it."""
        from .register_mapper import RegisterMapper

        bmap = RegisterMapper(self.dst.tile_mma.b_layout)
        elems = bmap.num_vector_items
        if self.dst.shape[1] != self.src.atom:
            raise ValueError(
                f"the operand N ({self.dst.shape[1]}) must equal the accumulator atom ({self.src.atom})"
            )
        where = {}  # (lane, row, col) -> register
        for lane in range(64):
            for r in range(self.src.regs):
                row, col = self.src.coords_int(lane, r)
                where[(lane, row, col)] = r
        perm = self.k_perm or (lambda k: k)
        out = []
        for step in range(self.steps):
            regs = []
            for e in range(elems):
                found = set()
                for lane in range(64):
                    n, kk = (int(v) for v in bmap.matrix_coordinates(lane, e)[:2])
                    key = step * self.k + perm(kk)
                    tile, row = divmod(key, self.src.atom)
                    r = where.get((lane, row, n))
                    if r is None:
                        raise ValueError(
                            f"AccToOperand: lane {lane} needs row {key} col {n} for step {step} "
                            f"element {e}, but another lane holds it (a cross-lane move)"
                        )
                    found.add((tile, r))
                if len(found) != 1:
                    raise ValueError(
                        f"AccToOperand: step {step} element {e} reads registers {sorted(found)} "
                        f"in different lanes; the operand needs one register per element"
                    )
                regs.append(found.pop())
            out.append(tuple(regs))
        return tuple(out)

    def pack(self, b: Any, elems: List[Any], dtype: Any) -> Any:
        """One operand from the cast elements of one step (`vec_pack`)."""
        return b.vec_pack(elems, dtype)

    def build(
        self, b: Any, step: int, value: Callable[[int, int], Any], dtype: Any
    ) -> Any:
        """The operand of K step `step`. For each element in `plan` order: `value(tile, reg)` makes the
        f32 value (the kernel computes it here, for example `exp2` and the row-sum add), then the atom
        casts it with `cast_f32_to`. One `vec_pack` closes the step. This keeps the control order
        `value, cast, value, cast, ... pack`."""
        elems = []
        for t, r in self.plan[step]:
            elems.append(b.cast_f32_to(value(t, r), dtype))
        return self.pack(b, elems, dtype)

    def __call__(self, b: Any, tiles: List[List[Any]], dtype: Any) -> List[Any]:
        """All operands: per step, `cast_f32_to` of each element in `plan` order, then `vec_pack`.
        `tiles[t][r]` is the f32 value of register `r` of tile `t`. A kernel that makes each value just
        before its cast (exp, row-sum add, cast) walks `plan` itself and calls `pack` per step.
        """
        return [
            self.pack(b, [b.cast_f32_to(tiles[t][r], dtype) for t, r in regs], dtype)
            for regs in self.plan
        ]


@dataclass(frozen=True)
class QkProduct:
    """`S^T = K Q^T` of one KV tile (F8): the accumulators hold the scores, row = key, column = query.

    For each 32-key block `nsub` of `n_sub`: the K operand of each of `steps` K steps is read from the K
    tile in LDS (`width` elements per lane; `step_elems` per step) and multiplied with the Q operand of the
    step. `scale` (optional) multiplies each score as it leaves the accumulator (gfx942 scales here; gfx950
    folds the scale into the exponential).
    """

    mma: MmaAtom
    k_tile: Any  # LdsTile
    n_sub: int
    steps: int
    step_elems: int
    width: int

    def scores(
        self,
        b: Any,
        k_lds: Any,
        slot: Any,
        lane_m: Any,
        d_base: Any,
        q_packs: List[Any],
        scale: Any = None,
    ) -> List[List[Any]]:
        c = b.const_i32
        out = []
        for nsub in range(self.n_sub):
            acc = self.mma.zero(b)
            krow = b.add(c(nsub * 32), lane_m)
            for s in range(self.steps):
                col = b.add(c(s * self.step_elems), d_base)
                k_pack = self.k_tile.load(b, k_lds, slot, krow, col, self.width)
                acc = self.mma(b, k_pack, q_packs[s], acc)
            if scale is None:
                out.append([b.vec_extract(acc, i) for i in range(self.mma.acc_elems())])
            else:
                out.append(
                    [
                        b.fmul(b.vec_extract(acc, i), scale)
                        for i in range(self.mma.acc_elems())
                    ]
                )
        return out
