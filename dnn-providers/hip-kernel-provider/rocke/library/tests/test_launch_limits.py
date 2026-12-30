# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The HIP launch limits have one home per engine: ``kernels.common.launch_limits``
and its C twin ``rocke/launch_limits.h`` (CPU only, no IR)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from kernels.common import attention_bwd_plan, attention_bwd_unified_plan
from kernels.common.launch_limits import HIP_GRID_YZ_MAX, grid_reason

_HEADER = (
    Path(__file__).resolve().parents[1]
    / "cpp"
    / "include"
    / "rocke"
    / "launch_limits.h"
)


def test_the_c_twin_holds_the_same_limit():
    if not _HEADER.is_file():
        pytest.skip("source tree only: the installed tests carry no C headers")
    text = _HEADER.read_text(encoding="utf-8")
    (value,) = re.findall(r"#define ROCKE_HIP_GRID_YZ_MAX (\d+)", text)
    assert int(value) == HIP_GRID_YZ_MAX == 65535


def test_the_attention_plans_read_the_shared_limit():
    assert attention_bwd_plan._GRID_YZ_MAX is HIP_GRID_YZ_MAX
    assert attention_bwd_unified_plan._GRID_YZ_MAX is HIP_GRID_YZ_MAX


@pytest.mark.parametrize(
    "grid, block, x_cap, max_items, want",
    [
        ((1, 1, 1), 256, 10, None, ""),
        ((10, 65535, 65535), 1024, 10, 10 * 1024, ""),
        ((1, 1, 1), 0, 10, None, "block of 0 threads exceeds 1024"),
        ((1, 1, 1), 1025, 10, None, "block of 1025 threads exceeds 1024"),
        ((0, 1, 1), 64, 10, None, "empty grid (0, 1, 1)"),
        ((1, 1, 0), 64, 10, None, "empty grid (1, 1, 0)"),
        ((11, 1, 1), 64, 10, None, "grid x = 11 exceeds 10"),
        ((10, 1, 1), 64, 10, 10 * 64 - 1, "grid x = 10 exceeds 10"),
        ((1, 65536, 1), 64, 10, None, "grid y = 65536 exceeds 65535"),
        ((1, 1, 65536), 64, 10, None, "grid z = 65536 exceeds 65535"),
    ],
)
def test_grid_reason_refuses_each_limit(grid, block, x_cap, max_items, want):
    assert grid_reason(grid, block, x_cap, max_items=max_items) == want
