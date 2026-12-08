# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""F32X emulation on gfx1250 needs at least two tiles per wave.

With WMMA v3, mfmaIter interleaves the F32X emulation WMMAs across the tiles of a
wave, so consecutive WMMAs write different accumulators. Solution therefore rejects
F32X emulation with MIWaveTile [1, 1]; plain f32 and two-tile F32X are accepted.
"""

import copy

import pytest

pytestmark = pytest.mark.unit


def _solution(assembler, iim, xf32: bool, waveTile: tuple):
    from tensilelite.Common.GlobalParameters import defaultSolution
    from tensilelite.Common.Types import IsaVersion
    from tensilelite.SolutionStructs.Problem import ProblemType
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa = IsaVersion(12, 5, 0)
    mi = [16, 16, 32 if xf32 else 4, 1, 1, *waveTile, 2, 2]
    problem = dict(OperationType="GEMM", DataType="S", DestDataType="S",
                   ComputeDataType="S", F32XdlMathOp="X" if xf32 else "S",
                   TransposeA=False, TransposeB=True, Batched=True)
    problem = ProblemType(problem, False).state
    params = copy.deepcopy(defaultSolution)
    params.update(ProblemType=problem, ISA=isa, MatrixInstruction=mi,
                  KernelLanguage="Assembly", WavefrontSize=32, DepthU=64,
                  TDMInst=3, TransposeLDS=-1, SourceSwap=True,
                  VectorWidthA=1, VectorWidthB=1, GlobalReadVectorWidthA=1,
                  GlobalReadVectorWidthB=1, PrefetchGlobalRead=2, PrefetchLocalRead=1,
                  ScheduleIterAlg=4, StaggerU=0, GlobalSplitU=1)
    params.update({"1LDSBuffer": 0})
    params.update(matrixInstructionToMIParameters(mi, isa, 32, problem, params["WorkGroup"], iim, True))
    return Solution(params, False, True, False, assembler, iim)


@pytest.mark.parametrize("xf32, waveTile, valid", [
    pytest.param(True, (1, 1), False, id="xf32-1x1"),
    pytest.param(True, (2, 1), True, id="xf32-2x1"),
    pytest.param(True, (1, 2), True, id="xf32-1x2"),
    pytest.param(False, (1, 1), True, id="f32-1x1"),
])
def test_f32x_emulation_needs_two_tiles(gp_gfx1250, assembler, gfx1250_iim, capsys,
                                        xf32, waveTile, valid):
    solution = _solution(assembler, gfx1250_iim, xf32, waveTile)
    out = capsys.readouterr().out
    assert solution["UseF32XEmulation"] == xf32
    assert solution["Valid"] == valid, out
    rejected = "requires at least two tiles per wave" in out
    assert rejected == (not valid), out
