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


def test_the_dgrad_and_wgrad_adapters_share_one_set_of_launch_bounds():
    """Both adapters take their launch bounds and plan digest from
    builders.common._conv_aot_common, so the two cannot drift apart."""
    from builders.common import _conv_aot_common as common
    from builders.common import convolution_backward_data as dgrad
    from builders.common import convolution_backward_filter as wgrad

    for module in (dgrad, wgrad):
        assert module._grid_reason is common.grid_reason
        assert module._fits_i32 is common.fits_i32
        assert module.fnv1a64 is common.fnv1a64
        assert module._INT32_MAX == common.INT32_MAX
    # FNV-1a 64 of nothing is its offset basis; one value is 8 little-endian bytes.
    assert common.fnv1a64(()) == 0xCBF29CE484222325
    assert common.fnv1a64((-1,)) == common.fnv1a64(((1 << 64) - 1,))
