# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The development knobs the Python unified-attention selectors read, for the
C++ parity tests.

The Python selectors (``kernels/common/attention_unified.py``) read
``HIPDNN_GFX942_*`` / ``HIPDNN_GFX950_*`` environment variables, development
knobs of the build-time library tree. The C++ engine reads no environment: it
always makes the choice Python makes with every knob unset. A parity test
therefore computes Python's reference with the knobs unset (``unset_knobs``)
and runs C++ with one knob set (``knob_set``): a C++ selector that read a knob
would diverge from that reference. Both are context managers that restore the
environment on exit.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from unittest import mock

__all__ = [
    "KNOB_SETTINGS",
    "knob_set",
    "knob_setting_id",
    "unset_knobs",
]

_KNOB_PREFIXES = ("HIPDNN_GFX942_", "HIPDNN_GFX950_")

#: One non-default setting per knob, each changing Python's choice for some
#: problem the parity grids hold; ``{}`` is every knob unset.
KNOB_SETTINGS: tuple[dict[str, str], ...] = (
    {},
    {"HIPDNN_GFX942_FLASH_WIDE": "0"},
    {"HIPDNN_GFX942_FLASH_WIDE": "2"},
    {"HIPDNN_GFX942_FLASH_MLIM": "0"},
    {"HIPDNN_GFX942_FLASH_MLIM": "d64"},
    {"HIPDNN_GFX942_K_SLICED_RING": "0"},
    {"HIPDNN_GFX942_K_SLICE_HD": "8"},
    {"HIPDNN_GFX942_K_LDSSEQ": "ck"},
    {"HIPDNN_GFX942_BF16_CFVST": "0"},
    {"HIPDNN_GFX942_D128_SMALLTILE_DK": "0"},
    {"HIPDNN_GFX942_3D_WKV": "0"},
    {"HIPDNN_GFX950_D128_SMALL_TILE": "0"},
    {"HIPDNN_GFX950_D128_SOFTMAX_INTERLEAVE": "0"},
)


def knob_setting_id(setting: Mapping[str, str]) -> str:
    """A pytest id for one entry of ``KNOB_SETTINGS``."""
    return ",".join(f"{name}={value}" for name, value in setting.items()) or "unset"


@contextmanager
def unset_knobs() -> Iterator[None]:
    """Remove every Python selector knob from the environment for the block."""
    with mock.patch.dict(os.environ):
        for name in [name for name in os.environ if name.startswith(_KNOB_PREFIXES)]:
            del os.environ[name]
        yield


@contextmanager
def knob_set(setting: Mapping[str, str]) -> Iterator[None]:
    """Set ``setting``'s knobs for the duration of the block."""
    with mock.patch.dict(os.environ, setting):
        yield
