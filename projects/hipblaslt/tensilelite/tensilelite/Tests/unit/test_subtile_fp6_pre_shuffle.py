# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The pre-shuffled fp6 K-step SGPRs and gate."""

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.Utilities import fp6KStepsInSgpr, isSubtileSwizzledFp6Tensor

pytestmark = pytest.mark.unit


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
