# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The ULP distance of the on-GPU ``use_exp2_fast`` tests (CPU only).

The stress tests hold knob-on output to within one output-dtype ULP of knob-off.
These cases pin that the distance counts representable values: a fixed float32
floor passes values that are thousands of bf16 steps apart. The helper needs only
numpy; ``ml_dtypes`` (an optional test dependency) is the independent oracle of
the next-representable-value case, which skips without it.
"""

from __future__ import annotations

import numpy as np
import pytest

from ._exp2fast_ulp import ordered_encoding, ulp_distance


def _distance(a, b, dtype):
    return int(ulp_distance(np.float32([a]), np.float32([b]), dtype)[0])


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_zero_and_a_tiny_normal_value_are_far_apart(dtype):
    # 2^-30 is a normal bf16 and 2^-14 a normal fp16: a fixed 2^-24 floor in
    # float32 units let a kernel return 0 for the bf16 one.
    tiny = 2.0**-30 if dtype == "bf16" else 2.0**-14
    assert _distance(0.0, tiny, dtype) > 1000


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_signed_zeros_are_the_same_value(dtype):
    assert _distance(0.0, -0.0, dtype) == 0


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        ("bf16", 1.0),  # the step above a power of two is 2^-7
        ("bf16", 1.9921875),  # the last value below a power of two
        ("bf16", 2.0**-126),  # the smallest normal bf16
        ("fp16", 1.0),
        ("fp16", 2.0**-14),  # the smallest normal fp16
    ],
)
def test_the_next_representable_value_is_one_step_away_at_every_size(dtype, value):
    fmt = pytest.importorskip("ml_dtypes").bfloat16 if dtype == "bf16" else np.float16
    below = np.float32([value]).astype(fmt)
    above = np.nextafter(below, np.array([np.inf], fmt))
    assert _distance(float(below[0]), float(above[0]), dtype) == 1


def test_the_step_across_zero_counts_the_subnormals_on_both_sides():
    smallest = float(np.finfo(np.float16).smallest_subnormal)
    assert _distance(-smallest, smallest, "fp16") == 2
    assert _distance(0.0, smallest, "fp16") == 1


def test_the_encoding_grows_with_the_value():
    values = np.float32([-3.0, -1.0, -(2.0**-20), 0.0, 2.0**-20, 1.0, 3.0])
    for dtype in ("fp16", "bf16"):
        assert (np.diff(ordered_encoding(values, dtype)) > 0).all()
