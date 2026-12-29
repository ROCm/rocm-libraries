# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for FP64 (8-byte element) support in the TDM load path.

Two layers are covered:

1. ``TensorDataMoverLoad.dataSizeShift`` -- the TDM descriptor ``data_size`` field
   is log2(element bytes) in a 2-bit field, so 8-byte ``double`` must encode
   as 3 and 16-byte f64-complex must be refused.  Pure Python, no toolchain.

2. ``Solution`` derivation for gfx1251 FP64 WMMA (v_wmma_f64_16x16x4_f64) with
   ``TDMInst=3`` -- the configuration validated end to end on FFM by
   ``Tests/common/gemm/gfx12/f64_tdm_gfx1251.yaml``.  For every layout the
   solution must be accepted, TDM must be enabled on A and B, the LDS layout
   must follow the global layout (TDM cannot transpose), and FP64 TileMajor
   operands must *not* require LDSTrInst (that rule is for <=2-byte types).
   These build real gfx1251 capability maps and skip if ``amdclang++`` cannot
   target gfx1251 or assemble its TDM and f64 WMMA instructions.
"""

import copy

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Components.TensorDataMover import TensorDataMoverLoad
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# 1. TDM descriptor data_size encoding
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dtype, expected",
    [
        ("d", 3),  # double, 8 B
        ("c", 3),  # complex float, 8 B
        ("s", 2),  # float, 4 B
        ("h", 1),  # half, 2 B
        ("b", 1),  # bfloat16, 2 B
        ("F8", 0),  # 1 B
    ],
)
def test_tdm_data_size_shift(dtype, expected):
    assert TensorDataMoverLoad.dataSizeShift(DataType(dtype)) == expected


def test_tdm_data_size_shift_metadata_is_byte():
    assert TensorDataMoverLoad.dataSizeShift(DataType("d"), isMetadata=True) == 0


def test_tdm_data_size_shift_rejects_f64_complex():
    # 16-byte elements do not fit the 2-bit data_size field.
    with pytest.raises(AssertionError, match="unsupported dtype for TDM data_size"):
        TensorDataMoverLoad.dataSizeShift(DataType("z"))


# ---------------------------------------------------------------------------
# 2. Solution derivation: gfx1251 FP64 WMMA + TDM
# ---------------------------------------------------------------------------
_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))
_GFX = "gfx1251"


@pytest.fixture(scope="module")
def gfx1251_iim():
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Toolchain.Validators import validateToolchain

    cxx = validateToolchain("amdclang++")
    isa = gfxToIsa(_GFX)
    iim = makeIsaInfoMap([isa], cxx)
    if not iim[isa].asmCaps["SupportedISA"]:
        pytest.skip(f"amdclang++ in this environment does not support {_GFX}")
    if not iim[isa].asmCaps.get("HasTDM", False):
        pytest.skip(f"assembler reports no TDM support for {_GFX}")
    if not iim[isa].asmCaps.get("HasWMMA_V3_f64", False):
        pytest.skip(f"assembler reports no f64 WMMA for {_GFX}")
    return iim


@pytest.fixture(scope="module")
def assembler():
    from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
    from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain

    cxx = validateToolchain("amdclang++")
    bundler = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
    return makeAssemblyToolchain(cxx, bundler, "default").assembler


@pytest.fixture(scope="module")
def _gp_gfx1251(gfx1251_iim):
    """Assign process-global parameters for gfx1251; restore after module."""
    from tensilelite.Common.GlobalParameters import assignGlobalParameters, globalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    saved_ds = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx1251_iim)
    yield
    globalParameters.clear()
    globalParameters.update(saved_gp)
    validParameters.clear()
    validParameters.update(saved_vp)
    defaultSolution.clear()
    defaultSolution.update(saved_ds)


# 4-wave MT32x32 FP64 tile: [M, N, K, B, MIBlockB, WaveTile0, WaveTile1, WaveGroup0, WaveGroup1]
_MI_4WAVE = [16, 16, 4, 1, 1, 1, 1, 2, 2]
# 2-wave MT64x16 FP64 tile
_MI_2WAVE = [16, 16, 4, 1, 1, 2, 1, 2, 1]


def _make_params(iim, transA, transB, mi=_MI_4WAVE, **overrides):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa(_GFX)
    problem_type = {
        "OperationType": "GEMM",
        "DataType": "d",
        "DestDataType": "d",
        "ComputeDataType": "d",
        "HighPrecisionAccumulate": False,
        "TransposeA": transA,
        "TransposeB": transB,
        "UseBeta": True,
        "Batched": True,
        "SupportUserArgs": True,
    }
    problem_type.update(overrides.pop("ProblemType", {}))

    params = {
        "ProblemType": problem_type,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": [32, 4, 1],
        "WavefrontSize": 32,
        "DepthU": 16,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4,
        "StaggerU": 0,
        "GlobalSplitU": 1,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "InnerUnroll": 1,
        "TransposeLDS": -1,
        "LdsPadA": -1,
        "LdsPadB": -1,
        "1LDSBuffer": 0,
        "VectorWidthA": -1,
        "VectorWidthB": -1,
        "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1,
        "GlobalReadVectorWidthB": -1,
        "SourceSwap": False,
        "ExpandPointerSwap": False,
        "TDMInst": 3,
        "TDMIterateMode": -1,
        "LDSTrInst": False,
        "StreamK": 0,
        "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "WorkGroupMapping": 1,
        "AssertSummationElementMultiple": 4,
        "AssertFree0ElementMultiple": 1,
        "AssertFree1ElementMultiple": 1,
    }
    params.update(overrides)
    params.update(
        matrixInstructionToMIParameters(
            mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim
        )
    )
    return params


def _derive(iim, assembler, capsys, transA, transB, **overrides):
    """Construct a Solution with reject printing on; return (sol, stdout)."""
    params = _make_params(iim, transA, transB, **overrides)
    sol = Solution(params, False, True, False, assembler, iim)
    return sol, capsys.readouterr().out


_LAYOUTS = [
    pytest.param(True, False, id="TN"),
    pytest.param(False, False, id="NN"),
    pytest.param(False, True, id="NT"),
    pytest.param(True, True, id="TT"),
]


@pytest.mark.parametrize("transA, transB", _LAYOUTS)
@pytest.mark.parametrize("mi", [_MI_4WAVE, _MI_2WAVE], ids=["4wave", "2wave"])
def test_f64_tdm_is_accepted(_gp_gfx1251, gfx1251_iim, assembler, capsys, transA, transB, mi):
    sol, out = _derive(gfx1251_iim, assembler, capsys, transA, transB, mi=mi)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol.get("enableTDMA") is True
    assert sol.get("enableTDMB") is True


@pytest.mark.parametrize("transA, transB", _LAYOUTS)
def test_f64_tdm_lds_layout_follows_global_layout(
    _gp_gfx1251, gfx1251_iim, assembler, capsys, transA, transB
):
    # TDM copies tiles as laid out in memory, so each operand is K-contiguous
    # in LDS exactly when it is K-contiguous in global memory (TLU == False).
    sol, out = _derive(gfx1251_iim, assembler, capsys, transA, transB)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    pt = sol["ProblemType"]
    assert bool(sol["UnrollMajorLDSA"]) == (not pt["TLUA"])
    assert bool(sol["UnrollMajorLDSB"]) == (not pt["TLUB"])


@pytest.mark.parametrize("transA, transB", _LAYOUTS)
def test_f64_tdm_tile_major_does_not_need_ldstr(
    _gp_gfx1251, gfx1251_iim, assembler, capsys, transA, transB
):
    # "TileMajor with TDM requires LDSTrInst" applies only to <=2-byte types;
    # 8-byte FP64 TileMajor operands are read without LDS-transpose.
    sol, out = _derive(gfx1251_iim, assembler, capsys, transA, transB, LDSTrInst=False)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert "requires LDSTrInst" not in out
    assert not sol.get("enableLDSTrA")
    assert not sol.get("enableLDSTrB")


def test_f64_tdm_rejects_mismatched_lds_layout(_gp_gfx1251, gfx1251_iim, assembler, capsys):
    # TN: both operands are K-contiguous in global memory; forcing a TileMajor
    # LDS layout (TransposeLDS=0) is impossible with TDM and must be rejected.
    sol, out = _derive(gfx1251_iim, assembler, capsys, True, False, TransposeLDS=0)
    assert sol.get("Valid") is False
    assert "layout mismatch" in out, f"unexpected reject reason: {out!r}"
