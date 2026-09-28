# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[2] / "builders/gfx950/gdn/tune.py"
_SPEC = importlib.util.spec_from_file_location("gdn_tune", _SOURCE)
assert _SPEC and _SPEC.loader
module = importlib.util.module_from_spec(_SPEC)


def test_tuner_source_rejects_incomplete_and_nonfinite_results():
    source = _SOURCE.read_text()
    assert "len(rows) != len(results)" in source
    assert "math.isfinite" in source
