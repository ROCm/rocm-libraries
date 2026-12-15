# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Solution template and kernel emission shared by the odd MIWaveTile mxfp8 subtile tests (gfx950)."""

import shutil

import pytest

from tensilelite.SolutionStructs.Solution import Solution


def make_params(gfx950_iim, mi, depth_u, **over):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx950")
    problem_type = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "b",
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32,
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": depth_u,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "LdsPadA": -1, "LdsPadB": -1, "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": False, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "DirectToLds": 1, "StreamK": 0,
        "PrefetchAcrossPersistent": 0, "UseSubtileImpl": True, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 4,
    }
    params.update(over)
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], gfx950_iim))
    return params


# The path a test takes when it names no DepthU: the single-period one.
_DEFAULT_PATH = dict(depth_u=256, PrefetchGlobalRead=1, PrefetchLocalRead=1)


def solve(gfx950_iim, assembler, mi, depth_u=None, **over):
    if depth_u is None:
        over = dict(_DEFAULT_PATH, **over)
        depth_u = over.pop("depth_u")
    params = make_params(gfx950_iim, mi, depth_u, **over)
    return Solution(params, False, True, False, assembler, gfx950_iim)


def emit(gfx950_iim, assembler, mi, depth_u=None, **over):
    if depth_u is None:
        over = dict(_DEFAULT_PATH, **over)
        depth_u = over.pop("depth_u")
    sol = solve(gfx950_iim, assembler, mi, depth_u=depth_u, **over)
    assert sol.get("Valid"), f"solution rejected: mi={mi} depth_u={depth_u}"
    assert bool(sol.get("_DualPeriodMXFP8")) == (depth_u == 128)
    return emit_solution(assembler, sol)


def emit_solution(assembler, sol):
    from tensilelite.Toolchain.Validators import validateToolchain
    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")

    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions, processKernelSource)
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.Common.Types import DebugConfig
    import rocisa

    for kernel in generateKernelObjectsFromSolutions([sol]):
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kernel["BaseName"] = "odd_mxfp8_probe"
        try:
            kernel.duplicate = False
        except Exception:
            pass
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
        assert res.err == 0, f"odd mxfp8 codegen failed (err={res.err}) mi={sol['MatrixInstruction']}"
        return res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src
    pytest.fail("no kernel object generated")
