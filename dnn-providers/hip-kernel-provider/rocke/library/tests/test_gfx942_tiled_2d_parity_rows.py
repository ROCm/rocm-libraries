# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx942 tiled 2D parity rows agree between the Python emitter and the bindings.

``prove_parity_binding`` keeps a copy of the emitter's ``_CONFIGS`` in
``attention_tiled_parity_configs.py`` and proves the engine against the C emitter
row by row. A row that sits at another index in the copy proves the engine against a
different config than the one the C emitter builds; nothing else compares the two
tables, so this test does. Host only. In the installed test tree the bindings table is
not installed, so there it skips through the ``SOURCE_TREE`` lane (``run_all.py``
runs it); in a source checkout a missing emitter or bindings file fails.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import kernels.common.attention_unified as au
import pytest
from rocke.tests.lanes import SOURCE_TREE, skip_until

_ROCKE = Path(__file__).resolve().parents[2]
_EMITTER = _ROCKE / "library" / "tests" / "parity" / "gfx942_attention_tiled_2d_emit.py"
_BINDINGS = (
    _ROCKE / "platform" / "cpp" / "bindings" / "attention_tiled_parity_configs.py"
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def test_bindings_rows_are_the_emitter_rows_in_order():
    if not (_ROCKE / "platform" / "python").is_dir():
        skip_until(
            SOURCE_TREE,
            reason="the bindings table is not installed; this is an installed tree",
        )
    assert _EMITTER.is_file(), _EMITTER
    assert _BINDINGS.is_file(), _BINDINGS
    emitter = _load(_EMITTER, "_gfx942_tiled_2d_parity_emitter")
    bindings = _load(_BINDINGS, "_gfx942_tiled_2d_parity_bindings")
    rows = bindings.GFX942_ATTENTION_TILED_2D
    assert sorted(emitter._CONFIGS) == list(range(len(emitter._CONFIGS)))
    assert len(rows) == len(emitter._CONFIGS)
    for index, row in enumerate(rows):
        assert row == emitter._CONFIGS[index], f"row {index}"


def _problem(hq, hkv, d, bs, dtype, window=0, n=1):
    return au.UnifiedAttentionProblem(
        total_q=n * 1024,
        num_seqs=n,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
        dtype=dtype,
        sliding_window=window,
        num_cus=304,
        num_kv_blocks=n * (1024 // bs) + 8,
    )


# The knob-on rows that stand for a kernel the knob defaults on for, with the
# problem whose factory spec each one is: the byte-identity gate only proves what the
# rows build, so a row that drifted from the production spec would prove nothing.
_PRODUCTION_ROWS = {
    88: _problem(32, 8, 128, 16, "fp16", n=4),
    96: _problem(32, 4, 64, 16, "bf16"),
    97: _problem(64, 8, 64, 32, "fp16"),
}


@pytest.mark.parametrize("index", sorted(_PRODUCTION_ROWS))
def test_production_rows_are_the_factory_specs(index, monkeypatch):
    if not (_ROCKE / "platform" / "python").is_dir():
        skip_until(
            SOURCE_TREE,
            reason="the parity emitters are not installed; this is an installed tree",
        )
    assert _EMITTER.is_file(), _EMITTER
    emitter = _load(_EMITTER, "_gfx942_tiled_2d_parity_emitter_production")
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", "gfx942")
    problem = _PRODUCTION_ROWS[index]
    expected = au._tiled_spec_from_problem(problem, "gfx942")
    assert expected.use_boundary_tile_mask
    row = emitter._CONFIGS[index]
    assert type(expected)(**row) == expected, index
