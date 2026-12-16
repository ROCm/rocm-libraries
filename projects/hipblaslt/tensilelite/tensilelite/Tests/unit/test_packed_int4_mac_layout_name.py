# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PackedInt4MacLayout names PackedInt4AB kernels only.

The three layouts emit different code, so PackedInt4AB kernels that differ only in the layout
must not dedup to one name. Every other kernel ignores the parameter and keeps its name.
"""

from copy import deepcopy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Naming import getKernelNameMin, getKeyNoInternalArgs

pytestmark = pytest.mark.unit


def _kernel(*, packed, layout):
    kernel = deepcopy(defaultSolution)
    kernel["ProblemType"] = {
        "OperationType": "GEMM",
        "DataType": "i8",
        "DestDataType": "h",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,
        "TransposeB": False,
        "Batched": True,
        "GroupedGemm": False,
        "UseBeta": True,
        "UseBias": 0,
        "UseScaleAB": "Vector",
        "PackedInt4AB": packed,
    }
    kernel["PackedInt4MacLayout"] = layout
    kernel["MacroTile0"] = 128
    kernel["MacroTile1"] = 96
    kernel["DepthU"] = 128
    kernel["MatrixInstM"] = 16
    kernel["MatrixInstN"] = 16
    kernel["MatrixInstB"] = 1
    kernel["MatrixInstruction"] = [16, 16, 16, 1]
    kernel["MIWaveTile"] = [4, 3]
    kernel["WorkGroup"] = [32, 4, 1]
    kernel["ISA"] = (11, 5, 1)
    return kernel


@pytest.mark.parametrize("layout", [0, 1, 2])
def test_packed_int4_kernel_name_carries_layout(layout):
    assert "_PIML%u" % layout in getKernelNameMin(_kernel(packed=True, layout=layout), False)


def test_packed_int4_layouts_have_distinct_names_and_keys():
    names = {getKernelNameMin(_kernel(packed=True, layout=v), False) for v in (0, 1, 2)}
    keys = {getKeyNoInternalArgs(_kernel(packed=True, layout=v), False) for v in (0, 1, 2)}
    assert len(names) == 3
    assert len(keys) == 3


@pytest.mark.parametrize("layout", [0, 1, 2])
def test_other_kernels_keep_their_name(layout):
    name = getKernelNameMin(_kernel(packed=False, layout=layout), False)
    assert "PIML" not in name
    assert name == getKernelNameMin(_kernel(packed=False, layout=1), False)
