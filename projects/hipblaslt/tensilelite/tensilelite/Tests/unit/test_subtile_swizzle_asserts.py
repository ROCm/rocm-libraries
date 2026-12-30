# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Swizzled MX fp8 subtile kernels derive the size asserts their read needs.

A wave of the pre-shuffled subtile read covers whole 128-K windows (the MFMA K, past the
64-element host K pad) and whole 16-row blocks of the swizzled operand's free dimension.
TensileLite derives AssertSummationElementMultiple 128 and the swizzled side's
AssertFree{0,1}ElementMultiple 16, so the predicates skip sizes the kernel cannot read.
"""

import copy
import shutil

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))
_MI16 = [16, 16, 128, 1, 1, 4, 4, 2, 2]


@pytest.fixture(scope="module")
def gfx950_iim():
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Toolchain.Validators import validateToolchain

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")
    isa = gfxToIsa("gfx950")
    iim = makeIsaInfoMap([isa], cxx)
    if not iim[isa].asmCaps["SupportedISA"]:
        pytest.skip("amdclang++ in this environment does not support gfx950")
    return iim


@pytest.fixture(scope="module")
def assembler():
    from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
    from tensilelite.Toolchain.Validators import validateToolchain, ToolchainDefaults

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")
    bundler = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
    return makeAssemblyToolchain(cxx, bundler, "default").assembler


@pytest.fixture(scope="module")
def _gp_gfx950(gfx950_iim):
    """Assign process-global parameters for gfx950; restore after the module."""
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    savedGp = copy.deepcopy(dict(globalParameters))
    savedVp = copy.deepcopy(dict(validParameters))
    savedDs = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx950_iim)
    yield
    globalParameters.clear()
    globalParameters.update(savedGp)
    validParameters.clear()
    validParameters.update(savedVp)
    defaultSolution.clear()
    defaultSolution.update(savedDs)


def _derive(gfx950_iim, assembler, dataType, mxBlockA, swizzle, asem, af0=1, af1=1):
    """Derive a DepthU 256 PGR1 subtile solution with the given (low) asserts."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx950")
    problemType = {
        "OperationType": "GEMM", "DataType": dataType, "DestDataType": "B",
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "StridedBatched": True,
        "MXBlockA": mxBlockA, "MXBlockB": 32,
    }
    for operand in swizzle:
        problemType["SwizzleTensor" + operand] = True
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": _MI16,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": 1, "DirectToLds": 1, "StreamK": 0, "UseSubtileImpl": True,
        "AssertSummationElementMultiple": asem,
        "AssertFree0ElementMultiple": af0, "AssertFree1ElementMultiple": af1,
    }
    # The MI parameters only read the 1D scale block size, so a 2D A scale is applied afterwards.
    miProblemType = dict(problemType, MXBlockA=32)
    params.update(matrixInstructionToMIParameters(
        _MI16, isa, params["WavefrontSize"], miProblemType, params["WorkGroup"], gfx950_iim))
    sol = Solution(params, True, True, False, assembler, gfx950_iim)
    assert sol["Valid"]
    return sol


_FP8 = ["F8", "B8"]
_SCALES = [32, [32, 32]]
_SCALE_IDS = ["scale1001", "scale1020"]


@pytest.mark.parametrize("scale", _SCALES, ids=_SCALE_IDS)
@pytest.mark.parametrize("dataType", _FP8)
@pytest.mark.parametrize("givenAsem,expectedAsem", [(32, 128), (64, 128), (128, 128), (256, 256)])
def test_fp8_swizzled_a_raises_k_and_m_asserts(_gp_gfx950, gfx950_iim, assembler, dataType, scale,
                                               givenAsem, expectedAsem):
    sol = _derive(gfx950_iim, assembler, dataType, scale, "A", givenAsem)
    assert sol["AssertSummationElementMultiple"] == expectedAsem
    assert sol["AssertFree0ElementMultiple"] == 16
    assert sol["AssertFree1ElementMultiple"] == 1


@pytest.mark.parametrize("dataType", _FP8)
@pytest.mark.parametrize("givenAsem,expectedAsem", [(32, 128), (64, 128), (256, 256)])
def test_fp8_swizzled_b_raises_k_and_n_asserts(_gp_gfx950, gfx950_iim, assembler, dataType,
                                               givenAsem, expectedAsem):
    sol = _derive(gfx950_iim, assembler, dataType, 32, "B", givenAsem)
    assert sol["AssertSummationElementMultiple"] == expectedAsem
    assert sol["AssertFree0ElementMultiple"] == 1
    assert sol["AssertFree1ElementMultiple"] == 16


@pytest.mark.parametrize("scale", _SCALES, ids=_SCALE_IDS)
@pytest.mark.parametrize("dataType", _FP8)
@pytest.mark.parametrize("givenAsem", [32, 64])
def test_fp8_unswizzled_asserts_are_untouched(_gp_gfx950, gfx950_iim, assembler, dataType, scale,
                                              givenAsem):
    sol = _derive(gfx950_iim, assembler, dataType, scale, "", givenAsem)
    assert sol["AssertSummationElementMultiple"] == givenAsem
    assert sol["AssertFree0ElementMultiple"] == 1
    assert sol["AssertFree1ElementMultiple"] == 1


@pytest.mark.parametrize("swizzle", ["A", "B"])
def test_fp4_swizzled_asserts_are_not_raised_pending_overread_decision(_gp_gfx950, gfx950_iim,
                                                                        assembler, swizzle):
    # Shipped fp4 swizzled logic carries ASEM 32, so raising it would rename shipped
    # solutions; see raiseSwizzledSubtileAsserts in Solution.py.
    sol = _derive(gfx950_iim, assembler, "F4", 32, swizzle, 32)
    assert sol["AssertSummationElementMultiple"] == 32
    assert sol["AssertFree0ElementMultiple"] == 1
    assert sol["AssertFree1ElementMultiple"] == 1


@pytest.mark.parametrize("swizzle,swizzledAf", [("A", "AFEM16_AFEM1"), ("B", "AFEM1_AFEM16")])
def test_fp8_swizzled_name_carries_derived_asserts(_gp_gfx950, gfx950_iim, assembler, swizzle,
                                                   swizzledAf):
    name = str(_derive(gfx950_iim, assembler, "F8", 32, swizzle, 32))
    assert "ASEM128" in name
    assert swizzledAf in name
