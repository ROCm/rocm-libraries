# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Swizzled subtile kernels outside the pre-shuffled layout's scope are rejected.

The pre-shuffled subtile read (StreamK start offsets, the K stride alignment) is
gated by isSubtileSwizzledTensor: TN, with fp4 on both operands or MX fp8 on both
operands, for any output type. Solution validation used to accept a swizzled
subtile kernel outside that gate and emit wrong addresses for it.
"""

import copy
import shutil

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))
_REJECT_REASON = "SwizzleTensor with UseSubtileImpl requires TN, MX fp8 on both operands or fp4 on both operands"
_MI16 = [16, 16, 128, 1, 1, 4, 4, 2, 2]
_MI32 = [32, 32, 64, 1, 1, 2, 2, 2, 2]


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


def _derive(gfx950_iim, assembler, capsys, mi, dataType, dest, mxBlockA, mxBlockB, transposeA,
            transposeB, swizzle, overrides=None):
    """Derive a DepthU 256 subtile solution and return it with the rejection text printed."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx950")
    problemType = {
        "OperationType": "GEMM", "DataType": dataType, "DestDataType": dest,
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": transposeA, "TransposeB": transposeB, "UseBeta": True,
        "Batched": True, "StridedBatched": True,
    }
    if mxBlockA:
        problemType["MXBlockA"] = mxBlockA
        problemType["MXBlockB"] = mxBlockB
    for operand in swizzle:
        problemType["SwizzleTensor" + operand] = True
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": 1, "DirectToLds": 1, "StreamK": 0, "UseSubtileImpl": True,
        "AssertSummationElementMultiple": 256,
    }
    params.update(overrides or {})
    # The MI parameters only read the 1D scale block size, so a 2D A scale is applied afterwards.
    miProblemType = dict(problemType, MXBlockA=mxBlockB) if mxBlockA else problemType
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], miProblemType, params["WorkGroup"], gfx950_iim))
    sol = Solution(params, True, True, False, assembler, gfx950_iim)
    return sol, capsys.readouterr().out


# (dataType, dest, MXBlockA, MXBlockB, TransposeA, TransposeB, swizzled operands)
_REJECTED = [
    ("F8", "B", 0, 0, True, False, "A"),
    ("F8", "B", 0, 0, True, False, "B"),
    ("F8", "B", 0, 0, True, False, "AB"),
    ("F4", "B", 32, 32, True, True, "A"),
    ("F4", "B", 0, 0, True, True, "A"),
    ("F4", "s", 32, 32, True, True, "A"),
]
_REJECTED_IDS = [
    "fp8-no-scales-swizzleA", "fp8-no-scales-swizzleB", "fp8-no-scales-swizzleAB",
    "fp4-mx-TT-swizzleA", "fp4-no-scales-TT-swizzleA", "fp4-mx-f32-TT-swizzleA",
]


@pytest.mark.parametrize("case", _REJECTED, ids=_REJECTED_IDS)
def test_out_of_gate_swizzled_subtile_is_rejected(_gp_gfx950, gfx950_iim, assembler, capsys, case):
    dataType, dest, mxA, mxB, ta, tb, swizzle = case
    sol, out = _derive(gfx950_iim, assembler, capsys, _MI16, dataType, dest, mxA, mxB, ta, tb, swizzle)
    assert not sol["Valid"]
    assert _REJECT_REASON in out


@pytest.mark.parametrize("swizzle", ["A", "B", "AB"])
@pytest.mark.parametrize("dataType", ["F8", "F4"])
def test_matrix_inst_32x32_swizzled_subtile_is_invalid(_gp_gfx950, gfx950_iim, assembler, capsys,
                                                       dataType, swizzle):
    sol, out = _derive(gfx950_iim, assembler, capsys, _MI32, dataType, "B", 32, 32, True, False,
                       swizzle)
    assert not sol["Valid"]
    assert "requires MatrixInst 16x16" in out


# (dataType, dest, MXBlockA, swizzled operands)
_ACCEPTED = [
    ("F8", "B", 32, "A"), ("F8", "B", 32, "B"), ("F8", "B", 32, "AB"),
    ("F8", "H", 32, "A"), ("F8", "H", 32, "B"),
    ("F8", "s", 32, "A"), ("F8", "s", 32, "B"),
    ("F4", "B", 32, "A"), ("F4", "B", 32, "B"), ("F4", "B", 32, "AB"),
    ("F4", "s", 32, "A"), ("F4", "s", 32, "B"), ("F4", "s", 32, "AB"),
    ("F8", "B", [32, 32], "A"),
]
_ACCEPTED_IDS = [
    "fp8-bf16-A", "fp8-bf16-B", "fp8-bf16-AB", "fp8-f16-A", "fp8-f16-B", "fp8-f32-A", "fp8-f32-B",
    "fp4-bf16-A", "fp4-bf16-B", "fp4-bf16-AB", "fp4-f32-A", "fp4-f32-B", "fp4-f32-AB",
    "fp8-bf16-A-scale32x32",
]


@pytest.mark.parametrize("case", _ACCEPTED, ids=_ACCEPTED_IDS)
def test_in_gate_swizzled_subtile_is_accepted(_gp_gfx950, gfx950_iim, assembler, capsys, case):
    dataType, dest, mxA, swizzle = case
    sol, out = _derive(gfx950_iim, assembler, capsys, _MI16, dataType, dest, mxA, 32, True, False,
                       swizzle)
    assert sol["Valid"], out


@pytest.mark.parametrize("swizzle", ["A", "B", "AB"])
def test_swizzled_subtile_rejects_global_split_u(_gp_gfx950, gfx950_iim, assembler, capsys, swizzle):
    """Without StreamK, the subtile kernel has no GSU reduction, so GlobalSplitU 2 is rejected."""
    sol, out = _derive(gfx950_iim, assembler, capsys, _MI16, "F8", "B", 32, 32, True, False, swizzle,
                       overrides={"GlobalSplitU": 2})
    assert not sol["Valid"]
    assert "requires GlobalSplitU=1" in out


@pytest.mark.parametrize("swizzle", ["A", "B", "AB"])
def test_swizzled_subtile_streamk_resolves_global_split_u(_gp_gfx950, gfx950_iim, assembler, capsys,
                                                         swizzle):
    """StreamK 3 stays valid with GlobalSplitU 2 because it replaces the GlobalSplitU split."""
    sol, out = _derive(gfx950_iim, assembler, capsys, _MI16, "F8", "B", 32, 32, True, False, swizzle,
                       overrides={"GlobalSplitU": 2, "StreamK": 3})
    assert sol["Valid"], out
