# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The interior-tile range of the tiled 2D ``use_boundary_tile_mask`` knob is exact.

``boundary_tile_bounds`` / ``boundary_tile_is_interior`` run here on a host shim of
the builder (integer ops with the device's truncating division), fed the way each
arch's builder feeds them from its own KV-tile range. The reference is brute force:
tile ``j`` is interior iff every valid row of the q-block sees every key of the
tile under the kernel's per-element mask. A tile the test calls interior that is
not would skip a mask the kernel needs (wrong output); one it calls boundary that
is interior would only cost speed, so the range must also be exact, not just safe.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from kernels.common.attention_tiled_2d_boundary_tile import (
    boundary_tile_bounds,
    boundary_tile_is_interior,
)


class _HostBuilder:
    """The integer ops of the builder the bounds use, with device semantics."""

    @staticmethod
    def const_i32(x):
        return int(x)

    @staticmethod
    def add(a, b):
        return a + b

    @staticmethod
    def sub(a, b):
        return a - b

    @staticmethod
    def div(a, b):
        # sdiv truncates toward zero.
        q = abs(a) // abs(b)
        return q if (a >= 0) == (b >= 0) else -q

    @staticmethod
    def select(cond, a, b):
        return a if cond else b

    @staticmethod
    def cmp_lt(a, b):
        return a < b

    @staticmethod
    def cmp_ge(a, b):
        return a >= b

    @staticmethod
    def land(a, b):
        return a and b

    @staticmethod
    def readfirstlane(v):
        return v


_B = _HostBuilder()


def _block_geometry(q_len, seq_len, q_block, block_q, tile, window, right, top_left):
    """The kernel's own per-q-block values: tile range and what the bounds read.

    Mirrors the KV-tile loop bounds of the gfx950 and gfx942 builders; gfx942 has
    no right bound and no top-left alignment, so it is the ``right == 0``,
    ``top_left == False`` case of the same formulas.
    """
    context_len = 0 if top_left else seq_len - q_len
    qb_start = q_block * block_q
    if right < 0:
        msp = seq_len
    else:
        msp = min(context_len + qb_start + block_q + right, seq_len)
    num_tiles = _B.div(msp + tile - 1, tile)
    qpos_hi = min(qb_start + block_q - 1, q_len - 1)
    if window > 0:
        first_allowed = context_len + qb_start - window + 1
        if right < 0:
            last_allowed = seq_len - 1
        else:
            last_allowed = context_len + qpos_hi + right
        tile_start = max(_B.div(first_allowed, tile), 0)
        tile_end = min(_B.div(last_allowed, tile) + 1, num_tiles)
    else:
        tile_start, tile_end = 0, num_tiles
    first_row_last_key = None if right < 0 else context_len + qb_start + right
    return dict(
        context_len=context_len,
        qb_start=qb_start,
        msp=msp,
        qpos_hi=qpos_hi,
        tile_start=tile_start,
        tile_end=tile_end,
        first_row_last_key=first_row_last_key,
    )


def _interior_by_formula(g, tile, window, kv_tile):
    lo, hi = boundary_tile_bounds(
        _B,
        tile_size=tile,
        max_seq_prefix_len=g["msp"],
        first_row_last_key=g["first_row_last_key"],
        last_row_diag=(g["context_len"] + g["qpos_hi"]) if window > 0 else None,
        window=window if window > 0 else None,
    )
    return boundary_tile_is_interior(_B, kv_tile, lo, hi)


def _interior_by_brute_force(g, tile, window, right, visited):
    """Per visited tile: every valid row sees every key, under the kernel's mask."""
    rows = np.arange(g["qb_start"], g["qpos_hi"] + 1)[:, None]
    diag = g["context_len"] + rows
    keys = np.arange(visited.start, visited.stop)[:, None] * tile + np.arange(tile)
    keys = keys.reshape(1, -1)
    ok = np.broadcast_to(keys < g["msp"], (len(rows), keys.size))
    if right >= 0:
        ok = ok & (keys <= diag + right)
    if window > 0:
        ok = ok & (diag - keys < window)
    return ok.reshape(len(rows), len(visited), tile).all(axis=(0, 2))


def _grid(arch):
    q_lens = (1, 5, 17, 100, 257)
    tiles = (16, 32, 64, 128)
    block_qs = (1, 8, 16, 128)
    windows = (0, 1, 7, 64, 300)
    rights = (0,) if arch == "gfx942" else (-1, 0, 5)
    top_lefts = (False,) if arch == "gfx942" else (False, True)
    for q_len, tile, block_q, window, right, top_left in itertools.product(
        q_lens, tiles, block_qs, windows, rights, top_lefts
    ):
        # Keyless rows (kv shorter than q), square, a short tail, a long context.
        for seq_len in sorted({max(q_len - 3, 1), q_len, q_len + 3, q_len + 100}):
            yield q_len, seq_len, tile, block_q, window, right, top_left


def _sampled_q_blocks(q_len, block_q):
    n = -(-q_len // block_q)
    return sorted({0, n // 3, n // 2, (2 * n) // 3, n - 1} & set(range(n)))


@pytest.mark.parametrize("arch", ("gfx950", "gfx942"))
def test_bounds_match_brute_force(arch):
    interior_tiles = boundary_tiles = 0
    for q_len, seq_len, tile, block_q, window, right, top_left in _grid(arch):
        for q_block in _sampled_q_blocks(q_len, block_q):
            g = _block_geometry(
                q_len, seq_len, q_block, block_q, tile, window, right, top_left
            )
            visited = range(g["tile_start"], max(g["tile_start"], g["tile_end"]))
            if len(visited) == 0:
                continue
            want = _interior_by_brute_force(g, tile, window, right, visited)
            got = np.array([_interior_by_formula(g, tile, window, j) for j in visited])
            assert (got == want).all(), (
                f"{arch} q={q_len} kv={seq_len} T={tile} BQ={block_q} W={window} "
                f"R={right} TL={top_left} qb={q_block}: formula {got.astype(int)} "
                f"vs brute force {want.astype(int)}"
            )
            interior_tiles += int(want.sum())
            boundary_tiles += int((~want).sum())
    # The grid exercises both kinds of tile, so the equality is not vacuous.
    assert interior_tiles > 1000 and boundary_tiles > 1000


def test_bounds_cover_most_tiles_on_long_causal():
    """A formula that is sound but vacuous (everything boundary) would pass the
    brute-force test of short cases; the long causal case must be mostly interior."""
    q_len = seq_len = 8192
    tile, block_q = 64, 16
    interior = visited = 0
    for q_block in range(q_len // block_q):
        g = _block_geometry(q_len, seq_len, q_block, block_q, tile, 0, 0, False)
        for j in range(g["tile_start"], g["tile_end"]):
            visited += 1
            interior += _interior_by_formula(g, tile, 0, j)
    assert interior / visited > 0.95
