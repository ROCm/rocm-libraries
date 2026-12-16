# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx11 (WMMA_V1, no ECC-half) 8-bit GEMM kernels whose A/B are read with a dimension other than K contiguous (NT):

- sub-dword global reads (GlobalReadVectorWidth 1 or 2 for int8) must stage every load in its own register, as on
  gfx12: before, the 4 byte loads of a dword shared one register and 3 of every 4 bytes were lost (wrong results).

CPU-only: the kernels are emitted, not run.
"""
import re
from copy import deepcopy

import pytest

from toolchain_test_helpers import shared_isa_info_map_or_skip

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def gfx1151_iim():
    return shared_isa_info_map_or_skip("gfx1151")


@pytest.fixture(scope="module")
def gp_gfx1151(gfx1151_iim):
    """globalParameters, validParameters and defaultSolution for gfx1151, restored afterwards."""
    from tensilelite.Common.GlobalParameters import assignGlobalParameters, defaultSolution, globalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved = [(params, deepcopy(dict(params))) for params in (globalParameters, validParameters, defaultSolution)]
    assignGlobalParameters({}, gfx1151_iim)
    yield
    for params, snapshot in saved:
        params.clear()
        params.update(snapshot)


def _int8NTParams(iim, waveTile, waveGroup, workGroup, depthU, grvw, **extra):
    """An int8-in, int32-out NT GEMM kernel for gfx1151 (16x16x16 WMMA, M/N-major LDS)."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa = gfxToIsa("gfx1151")
    mi = [16, 16, 16, 1, 1, waveTile[0], waveTile[1], waveGroup[0], waveGroup[1]]
    problemType = {
        "OperationType": "GEMM", "DataType": "I8", "DestDataType": "I", "ComputeDataType": "I",
        "HighPrecisionAccumulate": True, "TransposeA": False, "TransposeB": True, "UseBeta": True, "Batched": True,
    }
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi, "WorkGroup": workGroup, "WavefrontSize": 32,
        "DepthU": depthU, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1, "TransposeLDS": 0, "LdsPadA": 8,
        "LdsPadB": 8, "1LDSBuffer": 1, "VectorWidthA": 1, "VectorWidthB": 1, "GlobalReadVectorWidthA": grvw[0],
        "GlobalReadVectorWidthB": grvw[1], "LocalReadVectorWidth": -1, "ClusterLocalRead": 0, "SourceSwap": True,
        "WorkGroupMapping": 1,
    }
    params.update(extra)
    params.update(matrixInstructionToMIParameters(mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"], iim))
    return params


def _mainLoop(asm):
    return asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]


@pytest.mark.parametrize("grvw", [(1, 1), (1, 4), (4, 1), (2, 2)], ids=lambda g: "grvw%d_%d" % g)
def test_gfx11_int8_subdword_global_reads_use_distinct_registers(gp_gfx1151, gfx1151_iim, assembler, capsys, grvw):
    """Every sub-dword global load in the main loop writes its own register: none overwrites one whose data the
    matching LDS store has not consumed yet (the gfx12 one-register-per-load staging, now also on gfx11)."""
    from emit_test_helpers import emit_asm

    sol, asm = emit_asm(gfx1151_iim, assembler, _int8NTParams(gfx1151_iim, [1, 1], [2, 1], [32, 2, 1], 16, grvw))
    assert sol.get("Valid"), capsys.readouterr().out
    loop = _mainLoop(asm)
    dests = re.findall(r"buffer_load_(?:d16_(?:hi_)?u8|d16_(?:hi_)?b16|u8|u16)\s+([^,]+),", loop)
    assert dests, "no sub-dword global loads in the main loop"
    assert len(set(dests)) == len(dests), f"sub-dword loads share destination registers: {dests}"
