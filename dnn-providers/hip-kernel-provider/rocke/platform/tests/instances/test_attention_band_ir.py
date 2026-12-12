# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Offline tests for the runtime attention band helper (emission and validation).

The numeric behaviour of the band (keep rule, row validity, K tile range) is
exercised on device by ``test_attention_fwd_ext_numeric.py``.
"""

from __future__ import annotations

import re

import pytest

from rocke.core.ir import F32, I32, IRBuilder
from rocke.core.lower_llvm import _lower_kernel_to_llvm_python as lower
from rocke.helpers.attention_band import (
    I32_FAR,
    AttnRuntimeBounds,
    BandEmitter,
    is_band_bound_below_i32_far,
    is_left_or_right_bound_in_range,
    is_sliding_window_below_i32_far,
)


@pytest.mark.parametrize("field", ["left_bound", "right_bound"])
@pytest.mark.parametrize("value", [-2, -100])
def test_static_bound_below_minus_one_is_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        AttnRuntimeBounds(8, 8, **{field: value})


@pytest.mark.parametrize("value", [-1, 0, 3])
def test_static_bounds_accepted(value):
    AttnRuntimeBounds(8, 8, left_bound=value, right_bound=value)


def test_band_bound_check_refuses_from_i32_far_up_only():
    """The spec validators' band-bound check: below I32_FAR passes (the lower side
    is the caller's), I32_FAR and up are refused with the bound's name, the
    caller's spelling of "no bound" and the value."""
    for value in (-1, 0, I32_FAR - 1):
        assert is_band_bound_below_i32_far(
            "right_bound", value, unbounded_hint="-1 for unbounded"
        ) == (True, "")
    for value in (I32_FAR, 2**31 - 1):
        assert is_band_bound_below_i32_far(
            "right_bound", value, unbounded_hint="-1 for unbounded"
        ) == (
            False,
            (
                "right_bound must be < 1073741824 (2**30): a larger bound is past "
                "every key and would overflow the i32 band arithmetic; use -1 for "
                f"unbounded, got {value}"
            ),
        )
    assert is_sliding_window_below_i32_far(I32_FAR - 1) == (True, "")
    assert is_sliding_window_below_i32_far(I32_FAR) == (
        False,
        (
            "sliding_window must be < 1073741824 (2**30): a larger bound is past "
            "every key and would overflow the i32 band arithmetic; use 0 for no "
            f"window, got {I32_FAR}"
        ),
    )


@pytest.mark.parametrize(
    "name", ["left_bound", "right_bound", "window_left", "window_right"]
)
def test_left_or_right_bound_range_check_refuses_both_sides(name):
    """A bound where -1 means unbounded must be in [-1, I32_FAR): below -1 it
    is refused as not a bound, from I32_FAR up with the band-bound reason;
    each reason names the bound and the value."""
    for value in (-1, 0, I32_FAR - 1):
        assert is_left_or_right_bound_in_range(name, value) == (True, "")
    for value in (-2, -100):
        assert is_left_or_right_bound_in_range(name, value) == (
            False,
            f"{name} must be >= -1 (-1 = unbounded), got {value}",
        )
    for value in (I32_FAR, 2**31 - 1):
        assert is_left_or_right_bound_in_range(name, value) == (
            False,
            (
                f"{name} must be < 1073741824 (2**30): a larger bound is past every "
                "key and would overflow the i32 band arithmetic; use -1 for "
                f"unbounded, got {value}"
            ),
        )


def _builder(name="band"):
    b = IRBuilder(name)
    sq = b.param("sq", I32)
    sk = b.param("sk", I32)
    q = b.param("q", I32)
    k = b.param("k", I32)
    out = b.param("out", F32)
    return b, sq, sk, q, k, out


def _ops(bounds_kwargs):
    b2, sq, sk, q, k, _ = _builder()
    band = BandEmitter(b2, AttnRuntimeBounds(sq, sk, **bounds_kwargs))
    rb = band.row_band(q)
    keep = band.cell_keep(rb, k, band.col_in(k))
    return b2, rb, keep


def test_unbounded_static_band_has_no_diagonal_arithmetic():
    _, rb, _ = _ops({})
    assert rb.lo is None and rb.hi is None


def test_static_one_sided_band_sets_only_that_side():
    _, rb, _ = _ops(dict(right_bound=0))
    assert rb.hi is not None and rb.lo is None
    _, rb, _ = _ops(dict(left_bound=4))
    assert rb.lo is not None and rb.hi is None


def test_runtime_bounds_emit_a_negative_means_unbounded_select():
    b = IRBuilder("band_rt")
    sq = b.param("sq", I32)
    sk = b.param("sk", I32)
    left = b.param("left", I32)
    right = b.param("right", I32)
    q = b.param("q", I32)
    band = BandEmitter(b, AttnRuntimeBounds(sq, sk, 0, left, right))
    rb = band.row_band(q)
    assert rb.lo is not None and rb.hi is not None
    b.ret()
    ir = lower(b.kernel, arch="gfx942", llvm_flavor="llvm22")
    assert len(re.findall(r"\bselect\b", ir)) >= 2


@pytest.mark.parametrize("static_bounds", [True, False])
def test_k_tile_range_is_a_pair_of_i32_values(static_bounds):
    b = IRBuilder("band_range")
    sq = b.param("sq", I32)
    sk = b.param("sk", I32)
    q = b.param("q", I32)
    kwargs = dict(left_bound=5, right_bound=2)
    if not static_bounds:
        kwargs = dict(left_bound=b.param("l", I32), right_bound=b.param("r", I32))
    band = BandEmitter(b, AttnRuntimeBounds(sq, sk, 0, **kwargs))
    start, stop = band.k_tile_range(q, 16, 16)
    assert start.type.name == "i32" and stop.type.name == "i32"
    count = band.k_tile_count_ceil(16)
    assert count.type.name == "i32"
    b.ret()
    lower(b.kernel, arch="gfx942", llvm_flavor="llvm22")


def test_diag_offset_value_is_added_to_the_row():
    b = IRBuilder("band_diag")
    sq = b.param("sq", I32)
    sk = b.param("sk", I32)
    off = b.param("off", I32)
    q = b.param("q", I32)
    k = b.param("k", I32)
    band = BandEmitter(b, AttnRuntimeBounds(sq, sk, off, right_bound=0))
    rb = band.row_band(q)
    keep = band.cell_keep(rb, k, band.col_in(k))
    assert keep.type.name == "i1"
