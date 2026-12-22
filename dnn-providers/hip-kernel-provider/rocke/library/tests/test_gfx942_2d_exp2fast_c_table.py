# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The native tables of gfx942 tiled 2D default-on bodies are the Python tables.

``_GFX942_2D_EXP2_FAST_BODIES`` and ``_GFX942_2D_BOUNDARY_TILE_MASK_BODIES``
(``kernels/common/attention_unified.py``) and their native twins
``k_gfx942_2d_exp2_fast_bodies`` and ``k_gfx942_2d_boundary_tile_mask_bodies``
(``attention_unified_selectors.cpp``) are two copies of one decision, copied by hand
from the sweep's output. The selector parity
test compares what they resolve, but only where the native engine is built; this test
reads the C table's text and compares it to the Python table row by row, so a row that
drifts is caught on a host without an engine. Host only.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import kernels.common.attention_unified as au
import pytest
from rocke.tests.lanes import SOURCE_TREE, skip_until

_ROCKE = Path(__file__).resolve().parents[2]
_SELECTORS = (
    _ROCKE
    / "platform"
    / "cpp"
    / "instances"
    / "common"
    / "attention_unified_selectors.cpp"
)

# One row: {{"dtype", head, block, waves, tile, rows per wave, register_pv, sinks,
# windowed, "flash"}, {group sizes}}, the group list zero-terminated or G942_ANY.
_ROW = re.compile(
    r'\{\{"(?P<dtype>\w+)",\s*(?P<head>\d+),\s*(?P<block>\d+),\s*(?P<waves>\d+),\s*'
    r"(?P<tile>\d+),\s*(?P<rows>\d+),\s*(?P<regp>true|false),\s*(?P<sinks>true|false),"
    r'\s*(?P<window>true|false),\s*"(?P<flash>\w*)"\},\s*'
    r"(?P<groups>G942_ANY|\{[\d,\s]*\})\}"
)
_INSTALLED = "the native selector source is not installed; this is an installed tree"


def _c_table(symbol: str) -> list[tuple[tuple, tuple | None]]:
    text = _SELECTORS.read_text()
    start = text.index(f"{symbol}[] = {{")
    body = text[start : text.index("};", start)]
    rows = []
    for m in _ROW.finditer(body):
        key = (
            m["dtype"],
            int(m["head"]),
            int(m["block"]),
            int(m["waves"]),
            int(m["tile"]),
            int(m["rows"]),
            m["regp"] == "true",
            m["sinks"] == "true",
            m["window"] == "true",
            m["flash"],
        )
        if m["groups"] == "G942_ANY":
            groups = None
        else:
            groups = tuple(int(g) for g in re.findall(r"\d+", m["groups"]) if int(g))
        rows.append((key, groups))
    return rows


def _skip_in_installed_tree():
    if not (_ROCKE / "platform" / "python").is_dir():
        skip_until(SOURCE_TREE, reason=_INSTALLED)
    assert _SELECTORS.is_file(), _SELECTORS


@pytest.mark.parametrize(
    "symbol, table",
    [
        ("k_gfx942_2d_exp2_fast_bodies", "_GFX942_2D_EXP2_FAST_BODIES"),
        (
            "k_gfx942_2d_boundary_tile_mask_bodies",
            "_GFX942_2D_BOUNDARY_TILE_MASK_BODIES",
        ),
    ],
)
def test_c_table_rows_are_the_python_table_rows(symbol, table):
    _skip_in_installed_tree()
    python = getattr(au, table)
    rows = _c_table(symbol)
    keys = [key for key, _ in rows]
    assert len(set(keys)) == len(keys), "a body is listed twice in the C table"
    assert len(rows) == len(python), (
        "the parser read a different number of rows than the Python table holds "
        f"({len(rows)} vs {len(python)})"
    )
    assert dict(rows) == dict(python)


def test_the_sweep_prints_the_c_initializer_rows():
    """``analyze`` prints the C initializer rows the table is regenerated from: fed
    the Python table, it prints exactly the rows the C file holds, so a regeneration
    is a paste and not a hand copy."""
    _skip_in_installed_tree()
    sweep = importlib.import_module(
        "benchmarks.gfx942.attention.prefill.exp2_fast_2d_ab"
    )
    text = _SELECTORS.read_text()
    start = text.index("k_gfx942_2d_exp2_fast_bodies[] = {")
    held = [
        " ".join(line.split())
        for line in text[start : text.index("};", start)].splitlines()
        if line.strip().startswith("{{")
    ]
    printed = sweep.cpp_table_rows(au._GFX942_2D_EXP2_FAST_BODIES.items())
    assert held and sorted(printed) == sorted(held)


@pytest.mark.parametrize(
    "macro, constant",
    [
        ("G942_EXP2_FAST_WAVES_PER_EU", "_GFX942_2D_EXP2_FAST_WAVES_PER_EU"),
        (
            "G942_BTM_NARROW_WINDOW_MAX",
            "_GFX942_2D_BOUNDARY_TILE_MASK_NARROW_WINDOW_MAX",
        ),
        (
            "G942_BTM_WIDE_WINDOW_MIN",
            "_GFX942_2D_BOUNDARY_TILE_MASK_WIDE_WINDOW_MIN",
        ),
    ],
)
def test_c_constants_are_the_python_ones(macro, constant):
    _skip_in_installed_tree()
    match = re.search(rf"#define\s+{macro}\s+(\d+)", _SELECTORS.read_text())
    assert match, f"{macro} not found"
    assert int(match.group(1)) == getattr(au, constant)
