# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gemm_skinny native-layout configuration tables; the data is
skinny_native_table.json (DVC-tracked).

Generated from LightGBM surrogates of measured data per arch: the gemm_skinny
configuration searches on NN / TN / TT shapes (MN-contiguous operands read in
place), the RCR configuration searches (gfx950), and the dispatcher's
per-shape timings. For every bin ``(layout, M <= N, MN leading
dimension odd, floor(log2 min(M, N)) in 0..9, floor(log2 max(M, N)) in 7..15,
floor(log2 K) in 6..15)`` a table holds the configuration with the lowest
predicted time at the bin-center shape, over the candidate grid (atoms, wave
split, K chunk, prefetch depth, waves target of the split-K degree).

Entry: ``(wave_m_atoms, wave_n_atoms, warp_m, warp_n, warp_k, kc, prefetch,
waves_target, r, rx)``; ``waves_target`` 0 = no split-K, else the split-K
degree is chosen at dispatch to reach about that many waves; ``r`` = 100 x
the predicted time ratio hipBLASLt-best / this configuration, ``rx`` = 100 x
the predicted ratio hipBLASLt-best / the dispatcher's non-gemm_skinny pick
(the admission compares the two).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from ...assets import require_dvc_data


def _load_entries(name: str) -> list:
    path = require_dvc_data(Path(__file__).with_name(name))
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


SKINNY_NATIVE_TABLE: dict = {}
for _e in _load_entries("skinny_native_table.json"):
    SKINNY_NATIVE_TABLE.setdefault(_e[0], {})[tuple(_e[1:7])] = tuple(_e[7:])
del _e


def skinny_native_entry(
    arch: str, M: int, N: int, K: int, layout: str, ld_odd: bool
) -> Optional[tuple]:
    """The native table entry of a shape on ``arch`` (None outside it: no
    table for the arch, min(M, N) > 1023, or the RCR layout)."""
    table = SKINNY_NATIVE_TABLE.get(arch)
    if table is None:
        return None
    s, g = min(int(M), int(N)), max(int(M), int(N))
    bs = int(math.floor(math.log2(max(1, s))))
    if bs > 9:
        return None
    bg = min(15, max(7, int(math.floor(math.log2(max(1, g))))))
    bk = min(15, max(6, int(math.floor(math.log2(max(1, int(K)))))))
    return table.get((str(layout).upper(), int(M <= N), int(bool(ld_odd)), bs, bg, bk))
