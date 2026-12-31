# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pin the widerLDSTrMetadata gate in Solution on configurations measured on gfx1250.

Every case here builds a valid kernel; the gate only decides whether the metadata read is
widened to cover an iteration pair. The fallbacks below were each observed to miscompare on
hardware when forced wider, so a regression would be a silent wrong answer, not a build
failure. spmm_wider_ldstr_metadata.yaml covers the same cells under validation.
"""

import copy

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


def _solution(iim, assembler, *, innerUnroll, clr, plr, depthU=256):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    # bf16 Sparse=2 (metadata on B), MatrixInstK 64: MIInputPerThreadMetadata == 4 bytes,
    # one VGPR, which is the case wider exists for.
    mi = [16, 16, 64, 1, 1, 2, 4, 2, 2]
    problemType = {
        "OperationType": "GEMM", "DataType": "b", "DestDataType": "b", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": False, "TransposeB": False,
        "UseBeta": True, "Batched": True, "Sparse": 2, "MetadataLayout": 1,
    }
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": depthU,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": plr,
        "ClusterLocalRead": clr, "InnerUnroll": innerUnroll, "HalfPLR": 0,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "StreamK": 0,
        "TDMInst": 3, "UseSubtileImpl": False, "LDSTrInst": True, "LDSTrStoreShuffle": 2,
        "VectorWidthA": 2, "VectorWidthB": 1, "WorkGroupMapping": 8,
    }
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"], iim))
    return Solution(params, False, True, False, assembler, iim)


def _wider(sol):
    assert sol["Valid"], "the kernel itself must stay valid; the gate only falls back"
    return sol["widerLDSTrMetadata"]


@pytest.mark.parametrize("clr,plr", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_inner_unroll_1_engages(_gp_gfx1250, gfx1250_iim, assembler, clr, plr):
    # Control: the same shapes with InnerUnroll=1 run wider, so the fallbacks below are the
    # gate's doing and not an unreachable configuration.
    assert _wider(_solution(gfx1250_iim, assembler, innerUnroll=1, clr=clr, plr=plr)) == 1


@pytest.mark.parametrize("clr", [0, 1])
def test_inner_unroll_2_falls_back(_gp_gfx1250, gfx1250_iim, assembler, clr):
    # DepthU 256, MatrixInstK 64, InnerUnroll 2 -> LoopIters 2, which passes the pair-buffer
    # checks at PrefetchLocalRead 0. The LRA lane shift is one SWMMAC of K, but the odd
    # iteration needs InnerUnroll SWMMACs further on; forced wider, every result miscompared.
    sol = _solution(gfx1250_iim, assembler, innerUnroll=2, clr=clr, plr=0)
    assert sol["LoopIters"] == 2
    assert _wider(sol) == 0


@pytest.mark.parametrize("clr", [0, 1])
def test_prefetch_past_pair_buffers_falls_back(_gp_gfx1250, gfx1250_iim, assembler, clr):
    # LoopIters 4 gives two pair buffers; PrefetchLocalRead 3 reads (3 + 1) // 2 = 2 pairs
    # ahead and would overwrite the pair the odd iteration is about to read. Forced wider, it
    # miscompared at both ClusterLocalRead settings.
    sol = _solution(gfx1250_iim, assembler, innerUnroll=1, clr=clr, plr=3)
    assert sol["LoopIters"] == 4
    assert _wider(sol) == 0
