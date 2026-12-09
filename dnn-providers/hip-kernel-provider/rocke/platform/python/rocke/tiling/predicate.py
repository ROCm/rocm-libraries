# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Predicate atom (AICK-3607, F8): `CausalMask` on attention scores in the accumulator layout.

The scores `S^T = K Q^T` sit in the 32 x 32 accumulator layout: the accumulator row is the key and the
column is the query. A causal mask keeps a score when `key <= query + offset` and puts `fill` in the
other ones. The atom takes the key and the query of each register from `AccLayout.coords`, so the kernel
writes no lane arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

from .epilogue import AccLayout

__all__ = ["CausalMask"]


@dataclass(frozen=True)
class CausalMask:
    """Keep `S[key, query]` when `key <= query + offset`.

    **acc** is the score layout (`AccLayout.for_atom` of the QK atom). Rows are keys, columns queries.
    **block_keys** is the number of keys in one KV tile (the tile index times it is the first key).
    """

    acc: AccLayout
    block_keys: int

    def apply(
        self,
        b: Any,
        scores: List[List[Any]],
        parts: dict,
        tile: Any,
        query0: Any,
        fill: Any,
        offset: Any = 0,
    ) -> None:
        """Mask `scores[t][r]` in place. `parts` comes from `AccLayout.lane_parts`; `tile` is the KV
        tile index and `query0` the first query of the wave (IR values). `offset` is an int or an IR
        value (a bottom-right or lookahead shift)."""
        c = b.const_i32
        key0 = b.mul(tile, c(self.block_keys))
        query = b.add(query0, self.acc.coords(b, parts, 0)[1])
        if isinstance(offset, int):
            if offset:
                query = b.add(query, c(offset))
        else:
            query = b.add(query, offset)
        for t, regs in enumerate(scores):
            base = b.add(key0, c(t * self.acc.atom))
            for r in range(len(regs)):
                key = b.add(base, self.acc.coords(b, parts, r)[0])
                regs[r] = b.select(b.cmp_le(key, query), regs[r], fill)

    def diag_start(self, b: Any, block: Any, block_queries: int) -> Any:
        """The first KV tile that the mask touches in query block `block`: `block * block_queries / keys`."""
        return b.mul(block, b.const_i32(block_queries // self.block_keys))

    @staticmethod
    def body_end(b: Any, diag_start: Any, end: Any) -> Any:
        """The end of the loop without the mask: `min(diag_start, end)`."""
        return b.select(b.cmp_lt(diag_start, end), diag_start, end)

    @staticmethod
    def tail_start(b: Any, diag_start: Any) -> Any:
        """The start of the loop with the mask: `max(diag_start, 1)` (tile 0 ran in the prologue)."""
        c = b.const_i32
        return b.select(b.cmp_lt(diag_start, c(1)), c(1), diag_start)

    def last_tile(self, b: Any, block: Any, block_queries: int, tiles: Any) -> Any:
        """The end of the causal KV loop of query block `block`: `min((block + 1) * block_queries /
        block_keys, tiles)`. `tiles` is an int or an IR value (the KV tiles of the sequence).

        Top-left causal only (`apply` with `offset=0`): with a bottom-right offset the block sees
        more keys, and this end drops them."""
        if block_queries % self.block_keys:
            raise ValueError(
                f"{block_queries} queries per block are not whole KV tiles of {self.block_keys}"
            )
        c = b.const_i32
        n = c(tiles) if isinstance(tiles, int) else tiles
        per = block_queries // self.block_keys
        end = b.add(b.mul(block, c(per)), c(per))
        return b.select(b.cmp_lt(end, n), end, n)
