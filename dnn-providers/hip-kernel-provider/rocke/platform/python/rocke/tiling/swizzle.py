# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""XOR swizzles of an LDS tile: a value, a coordinate graph, and a conflict-free search.

A K-contiguous LDS tile has rows of `row_bytes` bytes, cut into 16-byte chunks. An XOR swizzle
stores chunk `c` of row `r` at chunk `c ^ f(r)`, with

    f(r) = ((r >> shift) << left) & (chunks - 1)

The two small integers `shift` and `left` describe every swizzle the GEMM kernels use:

| kernel                      | rows   | shift | left | f(r)                     |
|-----------------------------|--------|-------|------|--------------------------|
| gfx942 K32                  | 64 B   | 1     | 0    | `(r >> 1) & 3`           |
| gfx942 K64, gfx950 128 B    | 128 B  | 0     | 0    | `r & 7`                  |
| gfx950 64 B rows            | 64 B   | 2     | 1    | `((r >> 2) & 1) << 1`    |

The swizzle is a value (`XorSwizzle`), a coordinate graph built from the existing node kinds
(`graph`), and a callable for the `lds_swizzle=` argument of the load and store verbs
(`lds_swizzle`).

`conflict_free_swizzles` lists the members of that family that the public LDS predictor
(`rocke.analysis.lds`) calls conflict-free for the operand read of a 16-row matrix atom and for a
cooperative write. The list has several members. The choice among them is a tuning decision that
the CPU model cannot make: the kernels pick members that also keep the global-side addresses
coalesced. `derive_swizzle` takes the most spread member by default and names the rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

CHUNK_BYTES = 16
WAVE = 64
ATOM_ROWS = (
    16  # rows of one 16 x 16 matrix atom: lane % 16 is the row of an operand read
)
K_GROUPS = 4  # lane // 16 picks one of four K groups of the atom


def _log2(n: int) -> int:
    return n.bit_length() - 1


@dataclass(frozen=True)
class XorSwizzle:
    """`chunk' = chunk ^ (((row >> shift) << left) & (chunks - 1))` for rows of `row_bytes` bytes.

    `left == log2(chunks)` makes `f` always 0: the identity swizzle.

    `limit` caps the XOR value range: `f(r)` is masked with `limit - 1` instead of `chunks - 1`. The
    default 0 means `limit = chunks`. The gfx942 K128 kernel uses `limit = 8` on 16 chunks.
    """

    row_bytes: int
    shift: int
    left: int = 0
    chunk_bytes: int = CHUNK_BYTES
    limit: int = 0

    def __post_init__(self) -> None:
        chunks = self.row_bytes // self.chunk_bytes
        if self.chunk_bytes < 1 or self.chunk_bytes & (self.chunk_bytes - 1):
            raise ValueError(
                f"chunk_bytes must be a power of two, got {self.chunk_bytes}"
            )
        if self.row_bytes % self.chunk_bytes or chunks < 2 or chunks & (chunks - 1):
            raise ValueError(
                f"row_bytes must be a power-of-two number (>= 2) of {self.chunk_bytes}-byte chunks, "
                f"got {self.row_bytes}"
            )
        if not 0 <= self.shift:
            raise ValueError(f"shift must be >= 0, got {self.shift}")
        if not 0 <= self.left <= _log2(chunks):
            raise ValueError(f"left must be in [0, {_log2(chunks)}], got {self.left}")
        if self.limit and (
            self.limit & (self.limit - 1) or not 2 <= self.limit <= chunks
        ):
            raise ValueError(
                f"limit must be 0 or a power of two in [2, {chunks}], got {self.limit}"
            )

    @property
    def chunks(self) -> int:
        return self.row_bytes // self.chunk_bytes

    @property
    def span(self) -> int:
        """The XOR value range: `f(r)` is below `span`."""
        return self.limit or self.chunks

    @property
    def values(self) -> int:
        """How many rows of one period get a different XOR value (the number of distinct `f(r)`)."""
        return len({self.xor_value(r) for r in range(self.chunks << (self.shift + 1))})

    def xor_value(self, row: int) -> int:
        return ((row >> self.shift) << self.left) & (self.span - 1)

    def physical_chunk(self, row: int, chunk: int) -> int:
        return chunk ^ self.xor_value(row)

    def formula(self) -> str:
        r = f"(r >> {self.shift})" if self.shift else "r"
        if self.left >= _log2(self.span):
            return "0"
        if self.left:
            return f"(({r} << {self.left}) & {self.span - 1})"
        return f"({r} & {self.span - 1})"

    # -- coordinate graph ------------------------------------------------------------------------
    def graph(self, rows: int):
        """The graph `(row, chunk) -> (row, chunk_phys)` over `rows` rows, from the existing node kinds.

        `row` splits into `(row_hi, sel, row_lo)` with `unmerge`; `sel` is `(row >> shift)` modulo the
        number of values; `embed` shifts it left; `xor` flips the chunk. `rows` must be a multiple of the
        period of `f`.
        """
        from .tensor_transforms import (
            embed,
            inputs,
            make_transform_graph,
            outputs,
            unmerge,
            xor,
        )

        chunks = self.chunks
        used = (
            self.span >> self.left
        )  # distinct values of (row >> shift) that reach the xor
        if used <= 1:
            return make_transform_graph(
                inputs(row=rows, chunk=chunks), outputs("row", "chunk")
            )
        period = used << self.shift
        if rows % period:
            raise ValueError(
                f"rows {rows} is not a multiple of the period {period} of {self.formula()}"
            )
        if self.shift:
            split = unmerge(
                "row",
                ("row_hi", "sel_u", "row_lo"),
                (rows // period, used, 1 << self.shift),
            )
        else:
            split = unmerge("row", ("row_hi", "sel_u"), (rows // period, used))
        steps = [split]
        sel = "sel_u"
        if self.left:
            steps.append(embed(("sel_u",), "sel", (1 << self.left,)))
            sel = "sel"
        steps.append(xor((sel, "chunk"), ("sel_x", "chunk_phys")))
        return make_transform_graph(
            inputs(row=rows, chunk=chunks), *steps, outputs("row", "chunk_phys")
        )

    # -- verbs -----------------------------------------------------------------------------------
    def lds_swizzle(self, elem_bytes: int) -> Callable:
        """A callable for the `lds_swizzle=` argument of the tiling verbs.

        It takes `(b, positions)`, where the last position is the element index along the row and the one
        before it is the row, and returns the positions with the last one swizzled: whole chunks move
        and the elements inside a chunk keep their order. Only `div`, `mod`, `shl` and `xor` are used.
        """
        if elem_bytes < 1 or self.chunk_bytes % elem_bytes:
            raise ValueError(
                f"elem_bytes {elem_bytes} does not divide the {self.chunk_bytes}-byte chunk"
            )
        chunk_elems = self.chunk_bytes // elem_bytes
        used = self.span >> self.left
        shift_row, left_total = self.shift, self.left + _log2(chunk_elems)

        def swizzle(b, positions):
            if len(positions) < 2:
                return positions
            row, k = positions[-2], positions[-1]
            if used <= 1:
                return positions
            v = b.div(row, b.const_i32(1 << shift_row)) if shift_row else row
            v = b.mod(v, b.const_i32(used))
            v = b.shl(v, b.const_i32(left_total)) if left_total else v
            return positions[:-1] + [b.xor(k, v)]

        swizzle.vw_elems = chunk_elems
        limit = f"_m{self.limit}" if self.limit else ""
        swizzle.__name__ = (
            f"xor_swizzle_{self.row_bytes}B_s{self.shift}_l{self.left}{limit}"
        )
        return swizzle


# -- the conflict model --------------------------------------------------------------------------
def _accesses(
    row_bytes: int, sw: XorSwizzle, pattern: str, k_group: int, row_base: int
):
    from rocke.analysis.lds.model import LdsAccess

    chunks = sw.chunks
    out = []
    for lane in range(WAVE):
        if (
            pattern == "read"
        ):  # operand of a 16 x 16 atom: lane % 16 is the row, lane // 16 the K group
            row, chunk = (
                row_base + lane % ATOM_ROWS,
                (lane // ATOM_ROWS + K_GROUPS * k_group) % chunks,
            )
        else:  # cooperative write: consecutive lanes write consecutive chunks
            row, chunk = row_base + lane // chunks, lane % chunks
        out.append(
            LdsAccess(
                access_id=lane,
                lane=lane,
                lds_byte_address=row * row_bytes
                + sw.physical_chunk(row, chunk) * CHUNK_BYTES,
                access_width_bytes=CHUNK_BYTES,
            )
        )
    return out


def conflict_groups(target: str, sw: XorSwizzle) -> Tuple[int, int]:
    """`(read groups, write groups)`: the conflict groups the LDS predictor finds for `sw` on `target`.

    The read is `ds_read_b128` of one 16 x 16 atom operand, for every K group of the row and every row
    base that changes `f`. The write is `ds_write_b128` of consecutive chunks. 0 means conflict-free.
    """
    from rocke.analysis.lds.predict import predict_lds_conflicts

    row_bytes = sw.row_bytes
    k_groups = max(1, sw.chunks // K_GROUPS)
    bases = range(
        0, max(ATOM_ROWS, min(sw.chunks << sw.shift, 8 * ATOM_ROWS)), ATOM_ROWS
    )
    reads = writes = 0
    for base in bases:
        for kg in range(k_groups):
            r = predict_lds_conflicts(
                target=target,
                opcode="ds_read_b128",
                wave_size=WAVE,
                accesses=_accesses(row_bytes, sw, "read", kg, base),
            )
            reads += r.summary.conflict_group_count
        w = predict_lds_conflicts(
            target=target,
            opcode="ds_write_b128",
            wave_size=WAVE,
            accesses=_accesses(row_bytes, sw, "write", 0, base),
        )
        writes += w.summary.conflict_group_count
    return reads, writes


def conflict_free_swizzles(
    target: str, row_bytes: int, *, max_shift: int = 4
) -> List[XorSwizzle]:
    """Every swizzle of the `(shift, left)` family that the predictor calls conflict-free on `target`.

    Ordered by the rule of `derive_swizzle`: most distinct XOR values first, then smaller `shift`, then
    smaller `left`. The identity swizzle is in the list when the unswizzled tile has no conflict.
    """
    chunks = row_bytes // CHUNK_BYTES
    found = []
    for shift in range(max_shift + 1):
        for left in range(_log2(chunks) + 1):
            sw = XorSwizzle(row_bytes, shift, left)
            if left == _log2(chunks) and shift:
                continue  # the identity once is enough
            if conflict_groups(target, sw) == (0, 0):
                found.append(sw)
    found.sort(key=lambda s: (-s.values, s.shift, s.left))
    return found


def derive_swizzle(target: str, row_bytes: int) -> XorSwizzle:
    """The first member of `conflict_free_swizzles`: the swizzle that spreads rows over the most chunk
    positions. Raises `ValueError` when no member is conflict-free (use padding instead).

    The kernels do not always take this member. For example the gfx950 64-byte-row kernel uses a
    swizzle with 2 distinct values because it keeps the global addresses of a DMA load coalesced.
    Pass the member you want to `XorSwizzle` yourself, and check it with `conflict_groups`.
    """
    options = conflict_free_swizzles(target, row_bytes)
    if not options:
        raise ValueError(
            f"no XOR swizzle of the (shift, left) family is conflict-free for {row_bytes}-byte rows "
            f"on {target}; pad the rows instead"
        )
    return options[0]
