# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gemm_skinny configuration table; the data is skinny_table.json (DVC-tracked).

Generated from a LightGBM surrogate of measured gemm_skinny configuration
searches (gfx950): for every bin
``(dtype, M <= N, floor(log2 min(M, N)) in 0..9, floor(log2 max(M, N)) in 7..15,
floor(log2 K) in 6..15)`` the configuration with the lowest predicted time at
the bin-center shape, over the candidate grid (atoms, wave split, K chunk,
prefetch depth, waves target of the split-K degree).

Entry: ``(wave_m_atoms, wave_n_atoms, warp_m, warp_n, warp_k, kc, prefetch,
waves_target, r)``; ``waves_target`` 0 = no split-K, else the split-K degree is
chosen at dispatch to reach about that many waves; ``r`` = 100 x the predicted
time ratio hipBLASLt-best / this configuration (>= 100: predicted win), used by
the admission region.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from ...assets import require_dvc_data
from .skinny import skinny_dtype


def _load_entries(name: str) -> list:
    path = require_dvc_data(Path(__file__).with_name(name))
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


SKINNY_TABLE: dict = {
    tuple(e[:5]): tuple(e[5:]) for e in _load_entries("skinny_table.json")
}


def skinny_table_entry(M: int, N: int, K: int, dtype: str) -> Optional[tuple]:
    """The table entry of a shape (None outside the table: min(M, N) > 1023)."""
    s, g = min(int(M), int(N)), max(int(M), int(N))
    bs = int(math.floor(math.log2(max(1, s))))
    if bs > 9:
        return None
    bg = min(15, max(7, int(math.floor(math.log2(max(1, g))))))
    bk = min(15, max(6, int(math.floor(math.log2(max(1, int(K)))))))
    dt = "f16" if skinny_dtype(dtype) == "fp16" else "bf16"
    return SKINNY_TABLE.get((dt, int(M <= N), bs, bg, bk))


def skinny_table_plan(arch: str, M: int, N: int, K: int, dtype: str):
    """The table's SkinnyGemmSpec for a shape (``None`` when no entry)."""
    from dataclasses import replace

    from ...instances.common.gemm_skinny import SkinnyGemmSpec

    if arch not in ("gfx950", "gfx942"):
        return None
    e = skinny_table_entry(M, N, K, dtype)
    if e is None:
        return None
    ma, na, wm, wn, wk, kc, pf, tw, _r = e
    K = int(K)
    spec = SkinnyGemmSpec(
        dtype=skinny_dtype(dtype),
        wave_m_atoms=ma,
        wave_n_atoms=na,
        warp_m=wm,
        warp_n=wn,
        warp_k=wk,
        kc=kc,
        prefetch=pf,
        red_sync="sc1",
        kalign=8 if K % 8 == 0 else (2 if K % 2 == 0 else 1),
    )
    split = 1
    if tw:
        tiles = -(-int(M) // spec.tile_m) * -(-int(N) // spec.tile_n)
        steps = -(-K // spec.step_k)
        split = max(
            1, min(256, round(tw / max(1, tiles * spec.waves)), max(1, steps // wk))
        )
    return replace(spec, split=split, red_unroll=8 if split >= 16 else 4)
