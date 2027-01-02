# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx942 unified-attention prefill: rocKE variants vs AITER Triton (2D) and torch SDPA.

The legacy command line over ``rocke-attention-bench``: see
:mod:`benchmarks.common.attention_legacy_cli` for the flag mapping. ``--help``
lists the flags; ``--bench-arg ARG`` passes ``ARG`` to the harness.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a file: put the library and platform on the path
    _LIBRARY = Path(__file__).resolve().parents[4]
    sys.path[:0] = [str(_LIBRARY), str(_LIBRARY.parent / "platform" / "python")]

from benchmarks.common.attention_legacy_cli import prefill2d_main  # noqa: E402

if __name__ == "__main__":
    sys.exit(prefill2d_main("gfx942"))
