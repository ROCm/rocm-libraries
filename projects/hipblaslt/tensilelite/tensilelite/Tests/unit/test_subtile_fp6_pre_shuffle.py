# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The pre-shuffled fp6 swizzle geometry and gate."""

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.Utilities import (
    isSubtileSwizzledFp6Tensor, swizzleGeometry, swizzleTensorMaxDepthU,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", ["F6", "B6"])
def test_swizzle_geometry_takes_a_whole_fp6_lane(dtype):
    # A lane's 32 elements (24 B) are one block row; a block is the MFMA's 128 K.
    state = {"ProblemType": {"DataTypeA": DataType(dtype)}, "MIInputPerThreadA": 32,
             "MatrixInstM": 16, "MatrixInstN": 16, "MatrixInstK": 128, "WavefrontSize": 64}
    geometry = swizzleGeometry(state, "A")
    assert (geometry["laneSize"], geometry["swizzleK"], geometry["layoutK"]) == (32, 128, 128)


def test_fp6_depth_u_stops_at_the_load_immediate():
    # 1536 B K steps: DepthU 256 fits the 12-bit load immediate, 512 does not.
    assert 256 <= swizzleTensorMaxDepthU(16, DataType("F6").numBytes()) < 512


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
