# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The pre-shuffled fp6 constants and gate; the byte layout is tested with the
client that stages it (tests/SwizzleFp6PreShuffle_test.cpp)."""

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.Utilities import (
    TILE16_BYTES, TILE16_LOW_PLANE_BYTES, fp6KStepsInSgpr, isSubtileSwizzledFp6Tensor,
)

pytestmark = pytest.mark.unit


def test_a_block_is_two_planes_of_one_mfma_operand():
    assert TILE16_BYTES == 1536 and TILE16_LOW_PLANE_BYTES == 1024


@pytest.mark.parametrize("depthU, steps", [(256, []), (512, [3]), (1024, [3, 4, 5, 6, 7])])
def test_k_steps_past_the_load_immediate(depthU, steps):
    assert fp6KStepsInSgpr(depthU) == steps


@pytest.mark.parametrize("dtype, swizzle, subtile, expected", [
    ("F6", True, True, True),
    ("B6", True, True, True),
    ("F6", False, True, False),
    ("F8", True, True, False),
    ("F6", True, False, False),
])
def test_pre_shuffled_fp6_operand(dtype, swizzle, subtile, expected):
    kernel = {"UseSubtileImpl": subtile,
              "ProblemType": {"SwizzleTensorA": swizzle, "DataTypeA": DataType(dtype)}}
    assert isSubtileSwizzledFp6Tensor(kernel, "A") is expected
