# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Put the baselines package and rocKE's library / platform on the path."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[2]
_ROCKE = _SCRIPTS.parent / "rocke"
for path in (_SCRIPTS, _ROCKE / "library", _ROCKE / "platform" / "python"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
