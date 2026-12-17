# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native vs Python at and around every power-of-two / C int boundary, for every
numeric input of the batched contraction builder.

No field is held to a range: a zero warp count must be Python's
ZeroDivisionError, a value that overflows the twin's 32-bit arithmetic must give
Python's (unbounded) answer or exception, and the only allowed difference is the
documented ``NotImplementedError`` of a RESULT no C type can carry (see
``test_batched_contraction_cpp_matrix.py``: the oracle decides).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import rocke_engine  # noqa: F401 -- a missing engine is an error at collection, never a skip

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_batched_contraction_cpp_matrix as M  # noqa: E402
from batched_contraction_matrix import (
    TRAIT_INTS,
    TRAIT_OPT_INTS,
    TILE_BASE,
)  # noqa: E402

INT_MAX = 2**31 - 1
BOUNDS = [
    0,
    1,
    -1,
    2,
    4095,
    4096,
    4097,
    2**20 - 1,
    2**20,
    2**20 + 1,
    65535,
    65536,
    65537,
    2**30 - 1,
    2**30,
    2**30 + 1,
    INT_MAX - 1,
    INT_MAX,
    INT_MAX + 1,
    -INT_MAX,
    -(2**31),
    -(2**31) - 1,
]
FIELDS = (
    [f"tile.{k}" for k in TILE_BASE]
    + ["wave_size", "block_size", "batch_shape[0]", "grid.m", "grid.n"]
    + [f"trait.{k}" for k in TRAIT_INTS]
    + [f"trait.{k}" for k in TRAIT_OPT_INTS]
)
CASES = [(f, f"{v}", v) for f in FIELDS for v in BOUNDS]


def _id(c):
    return f"{c[0]}::{c[1]}"


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_boundary_value_native_equals_python(case):
    field, _label, value = case
    try:
        M.make_spec(field, value)
    except Exception:  # noqa: BLE001 - Python's constructor refuses
        return
    seen: set = set()
    for op in M.OPS:
        py = M._run(lambda: M._python(op, field, value))
        if op in M.ROUTED_OPS:
            for mode in ("cpp", "both"):
                oracle_fn, oracle_py, truth = M._python, py, py
                if mode == "both" and op in ("ll", "llir"):
                    oracle_fn = M._python_both_pair
                    oracle_py = M._run(lambda: M._python_both_pair(op, field, value))
                    truth = oracle_py
                    if oracle_py[0] == "ok":
                        truth = ("ok", oracle_py[1][0 if op == "ll" else 1])
                r = M._run(lambda: M._routed(op, field, value, mode))
                M._check(
                    case, op, f"routed {mode}", oracle_fn, oracle_py, truth, r, seen
                )
        if op in M.DIRECT_OPS:
            d = M._run(lambda: M._direct(op, field, value))
            M._check(case, op, "direct", M._python, py, py, d, seen)
