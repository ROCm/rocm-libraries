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
