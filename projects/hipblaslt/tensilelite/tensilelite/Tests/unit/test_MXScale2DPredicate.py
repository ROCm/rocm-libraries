# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only checks that every 2D MX scale decision derives from isMx2DSubtileScale.

The host scale rows per group, the selected scale geometry, the TileInfo-side isScale2D and the
Solution-level support check must never disagree about whether the 2D A scale is in use.
"""

import itertools
from types import SimpleNamespace

import pytest

from rocisa.enum import DataTypeEnum

from tensilelite.Common.DataType import DataType
from tensilelite.Common.MxScaleLayout import (
    MX_SCALE_2D_ROWS_PER_GROUP, isMx2DSubtileScale, mxHostScaleRowsPerGroup,
)
from tensilelite.Components.Subtile.Kernel import selectMXScaleGeometry
from tensilelite.Components.Subtile.SubtileScaleEmit import isScale2D
from tensilelite.SolutionStructs.Solution import _isMx2DSubtileAScaleSupported

pytestmark = pytest.mark.unit

_GFX950 = (9, 5, 0)
_GFX942 = (9, 4, 2)
_FP8 = DataTypeEnum.Float8
_FP4 = DataTypeEnum.Float4

_ISAS = [_GFX950, _GFX942]
_SUBTILE = [True, False]
_FREE_A = [1, 32, 64]
_TCS = ["MXSA", "MXSB", "A"]
_DTYPES = [_FP8, _FP4]


def _dtype(enum):
    return DataType(enum)


def _state(isa, subtile, freeA, dtype, mxBlockA=32, mxBlockB=32, freeB=1, inst=(16, 16, 128),
           scaleFormat="HostPreSwizzle", transposeA=True, transposeB=False):
    return {
        "UseSubtileImpl": subtile,
        "ISA": isa,
        "MatrixInstM": inst[0],
        "MatrixInstN": inst[1],
        "MatrixInstK": inst[2],
        "MXScaleFormat": scaleFormat,
        "ProblemType": {
            "DataTypeA": _dtype(dtype),
            "DataTypeB": _dtype(dtype),
            "MXBlockA": mxBlockA,
            "MXBlockB": mxBlockB,
            "MXBlockFreeA": freeA,
            "MXBlockFreeB": freeB,
            "TransposeA": transposeA,
            "TransposeB": transposeB,
        },
    }


@pytest.mark.parametrize("isa,subtile,freeA,tc,dtype",
                         itertools.product(_ISAS, _SUBTILE, _FREE_A, _TCS, _DTYPES))
def test_host_rows_per_group_follows_the_predicate(isa, subtile, freeA, tc, dtype):
    kernel = _state(isa, subtile, freeA, dtype)
    is2D = isMx2DSubtileScale(kernel, tc)
    assert (mxHostScaleRowsPerGroup(kernel, tc) == MX_SCALE_2D_ROWS_PER_GROUP) == is2D


@pytest.mark.parametrize("isa,subtile,freeA,tc",
                         itertools.product(_ISAS, _SUBTILE, _FREE_A, ["MXSA", "MXSB"]))
def test_8bit_geometry_and_tile_info_follow_the_predicate(isa, subtile, freeA, tc):
    kernel = _state(isa, subtile, freeA, _FP8)
    rows = mxHostScaleRowsPerGroup(kernel, tc)
    assert selectMXScaleGeometry(kernel, tc).gr.scaleLayout.rowsPerGroup == rows
    assert isScale2D(SimpleNamespace(scaleRowsPerGroup=rows)) == isMx2DSubtileScale(kernel, tc)


def test_support_check_refines_the_predicate():
    outcomes = set()
    otherKeys = list(itertools.product([(16, 16, 128), (32, 32, 64)], [32, 1], [1, 32],
                                       ["HostPreSwizzle", "NoSwizzle"], [True, False]))
    for isa, subtile, freeA, dtype in itertools.product(_ISAS, _SUBTILE, _FREE_A, _DTYPES):
        for inst, mxBlockA, freeB, scaleFormat, transposeA in otherKeys:
            state = _state(isa, subtile, freeA, dtype, mxBlockA=mxBlockA, freeB=freeB, inst=inst,
                           scaleFormat=scaleFormat, transposeA=transposeA)
            supported = _isMx2DSubtileAScaleSupported(state)
            outcomes.add(supported)
            assert not supported or isMx2DSubtileScale(state, "MXSA")
    assert outcomes == {True, False}


def test_support_check_positive_and_fp4_cases():
    assert _isMx2DSubtileAScaleSupported(_state(_GFX950, True, 32, _FP8))
    assert not _isMx2DSubtileAScaleSupported(_state(_GFX950, True, 32, _FP4))
