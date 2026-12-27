# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import copy
import re
import shutil

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution, globalParameters
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def _gp_gfx1250(gfx1250_iim):
    from tensilelite.Common.GlobalParameters import assignGlobalParameters

    saved = (copy.deepcopy(dict(globalParameters)), copy.deepcopy(dict(validParameters)),
             copy.deepcopy(dict(defaultSolution)))
    assignGlobalParameters({}, gfx1250_iim)
    yield
    for target, state in zip((globalParameters, validParameters, defaultSolution), saved):
        target.clear()
        target.update(state)


def _params(iim, miwt1, vwb, rotate, pad=0):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    mi = [16, 16, 32, 1, 1, 4, miwt1, 2, 2]
    problem_type = {
        "OperationType": "GEMM", "DataType": "b", "DestDataType": "b", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False,
        "UseBeta": True, "Batched": True,
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 128 if miwt1 == 7 else 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": -1, "LdsPadA": 0, "LdsPadB": pad,
        "LdsBlockSizePerPadA": 0, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0,
        "VectorWidthA": 4, "VectorWidthB": vwb, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": True,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3,
        "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": 1,
        "LDSSegmentBRotate": rotate, "StreamK": 0, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": False, "StoreRemapVectorWidth": 0, "DirectToVgprA": False,
        "DirectToVgprB": False, "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1,
        "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
    }
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim))
    return params


def _solution(iim, assembler, miwt1, vwb, rotate):
    return Solution(_params(iim, miwt1, vwb, rotate), False, True, False, assembler, iim)


@pytest.mark.parametrize("miwt1", [4, 6, 8])
def test_auto_vwb_keeps_two_groups_with_rotate(_gp_gfx1250, gfx1250_iim, assembler, miwt1):
    sol = _solution(gfx1250_iim, assembler, miwt1, -1, 1)
    assert sol["MIWaveTile"][1] // sol["VectorWidthB"] >= 2
    assert sol["VectorWidthB"] == min(
        _solution(gfx1250_iim, assembler, miwt1, -1, 0)["VectorWidthB"], 1 << ((miwt1 // 2).bit_length() - 1))


@pytest.mark.parametrize("miwt1", [4, 6, 8])
def test_auto_vwb_without_rotate_keeps_default(_gp_gfx1250, gfx1250_iim, assembler, miwt1):
    assert _solution(gfx1250_iim, assembler, miwt1, -1, 0)["VectorWidthB"] > 1


def test_explicit_vwb_not_capped_by_rotate(_gp_gfx1250, gfx1250_iim, assembler):
    assert _solution(gfx1250_iim, assembler, 4, 4, 1)["VectorWidthB"] == 4
