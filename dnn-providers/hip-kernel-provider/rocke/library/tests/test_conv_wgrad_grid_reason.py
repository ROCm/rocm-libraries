# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``_grid_reason`` refuses a grid whose x extent exceeds 2^32 work-items even
when its block count is under the cap (a wide per-channel fold)."""

from builders.common.convolution_backward_filter import _grid_reason

_I32 = 2**31 - 1


def test_x_extent_past_32_bit_work_items_is_refused():
    assert "work-items" in _grid_reason((2**22, 1, 1), 1024, _I32)


def test_x_extent_just_under_32_bits_launches():
    assert _grid_reason((2**22 - 1, 1, 1), 1024, _I32) == ""
