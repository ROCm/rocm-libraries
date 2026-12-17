# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The pre-shuffled fp6 DepthU limit and gate."""

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.Utilities import isSubtileSwizzledFp6Tensor, swizzledFp6DepthUFitsLoadImmediate

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("depthU, fits", [(128, True), (256, True), (512, False)])
def test_depth_u_fits_the_load_immediate(depthU, fits):
    assert swizzledFp6DepthUFitsLoadImmediate(depthU) is fits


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
