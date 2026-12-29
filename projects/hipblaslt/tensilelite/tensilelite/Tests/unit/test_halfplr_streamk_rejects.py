# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Solution-validation guards for HalfPLR on StreamK (SK3) on gfx1250.

These are the unit-test replacement for the former
``tensilelite/Tests/common/streamk/gfx1250/core/sk_halfplr_reject.yaml`` negative
config. Instead of round-tripping a benchmark run to inspect ``reject:`` log
lines, we build a fully-derived gfx1250 StreamK HalfPLR ``Solution`` in-process
and assert that each incompatible knob is rejected with its exact diagnostic,
plus a positive assertion that the known-good combination is *accepted* (so the
guards do not over-reject).

The harness mirrors the ``SolutionEdges`` characterization suite: real gfx1250
capability maps from ``makeIsaInfoMap`` (needs ``amdclang++``; the module skips
if the toolchain cannot target gfx1250) and a real assembler, feeding
``Solution.__init__`` which runs ``assignDerivedParameters`` end-to-end. The
reject reason is captured from stdout via ``capsys`` exactly as
``test_PrefetchAcrossPersistent`` does.

The base solution is the known-good pure-F8 (F8/F8/S) TN StreamK=3 HalfPLR
candidate from ``Tests/common/persistent/gfx1250/streamk/halfplr_f8gemm_tdm.yaml``
(TDMInst=3, PLR=1, PGR=2, MIWaveTile [2,2], InnerUnroll=1, WavefrontSize=32,
SIA=4, PAP=0, UseSubtileImpl=0); each negative test flips exactly one knob.
"""

import copy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


# Snapshot the pristine process-global defaultSolution at import time (collection
# runs before any test executes). Sibling unit tests mutate it in place (e.g.
# test_MatrixInstructionConversion injects a raw "ProblemType" key), which makes
# Solution.__init__'s `for key in defaultSolution` loop overwrite the derived
# ProblemType object and break Solution construction in an order-dependent way.
_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))


# ---------------------------------------------------------------------------
# Module-scoped toolchain fixtures (real gfx1250 caps + assembler).
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _gp_gfx1250(gfx1250_iim):
    """Assign process-global parameters for gfx1250; restore after module."""
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    saved_ds = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx1250_iim)
    yield
    globalParameters.clear()
    globalParameters.update(saved_gp)
    validParameters.clear()
    validParameters.update(saved_vp)
    defaultSolution.clear()
    defaultSolution.update(saved_ds)


# ---------------------------------------------------------------------------
# Base solution: known-good pure-F8 TN StreamK=3 HalfPLR (from
# streamk/halfplr_f8gemm_tdm.yaml). Mirrors the SolutionEdges gfx1250 helper.
# ---------------------------------------------------------------------------
def _make_params(gfx1250_iim, mi=None, **overrides):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    if mi is None:
        # [M, N, K, B, ?, MIWaveTile0, MIWaveTile1, WaveGroup0, WaveGroup1]
        # MIWaveTile = [mi[5], mi[6]] = [2, 2] -> even (HalfPLR requires even).
        mi = [16, 16, 128, 1, 1, 2, 2, 2, 2]
    pt = overrides.pop("ProblemType", {})
    problem_type = {
        "OperationType": "GEMM",
        "DataType": "F8",
        "DestDataType": "F8",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,   # TN: UnrollMajorLDSA=True satisfies HalfPLR packing.
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
    }
    problem_type.update(pt)

    params = {
        "ProblemType": problem_type,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1],
        "WavefrontSize": 32,
        "DepthU": 256,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4,          # StinkyTofu: required for HalfPLR on StreamK.
        "StaggerU": 0,
        "GlobalSplitU": 0,
        "InnerUnroll": 1,
        "TransposeLDS": -1,
        "LdsPadA": -1,
        "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1,
        "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0,
        "VectorWidthA": -1,
        "VectorWidthB": -1,
        "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1,
        "GlobalReadVectorWidthB": -1,
        "LocalReadVectorWidth": -1,
        "SourceSwap": False,
        "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "TDMInst": 3,
        "LDSTrInst": False,
        "StreamK": 3,
        "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": False,
        "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False,
        "WorkGroupMapping": 1,
        "HalfPLR": 1,
    }
    params.update(overrides)
    mi_params = matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], gfx1250_iim
    )
    params.update(mi_params)
    return params


def _derive(gfx1250_iim, assembler, capsys, **overrides):
    """Construct a Solution with reject printing on; return (sol, stdout)."""
    params = _make_params(gfx1250_iim, **overrides)
    # printSolutionRejectionReason=True so reject() writes the reason to stdout.
    sol = Solution(params, False, True, False, assembler, gfx1250_iim)
    out = capsys.readouterr().out
    return sol, out


# ---------------------------------------------------------------------------
# Positive: the known-good combination must be ACCEPTED (guard vs over-reject).
# ---------------------------------------------------------------------------
def test_halfplr_streamk_sk3_sia4_is_accepted(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """HalfPLR=1 + StreamK=3 + SIA=4 + PAP=0 + UseSubtileImpl=0 is valid.

    This is the survivor from streamk/halfplr_f8gemm_tdm.yaml; if it were rejected
    the three guards below would be vacuously satisfied, so this pins the
    accept path.
    """
    sol, out = _derive(gfx1250_iim, assembler, capsys)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    # Sanity: the HalfPLR block ran and derived its A/B split.
    assert sol.get("HalfPLRA") is True


# ---------------------------------------------------------------------------
# Positive: every HalfPLR tensor mask and PGR depth is accepted.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("half_plr", [1, 2, 3])
@pytest.mark.parametrize("pgr", [1, 2])
def test_halfplr_supports_prefetch_across_persistent(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr, pgr
):
    sol, out = _derive(
        gfx1250_iim,
        assembler,
        capsys,
        HalfPLR=half_plr,
        PrefetchGlobalRead=pgr,
        PrefetchAcrossPersistent=1,
        StreamKForceDPOnly=1,
        AssertSummationElementMultiple=256,
    )
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol.get("HalfPLRA") is bool(half_plr & 1)
    assert sol.get("HalfPLRB") is bool(half_plr & 2)


@pytest.mark.parametrize("half_plr", [1, 2, 3])
@pytest.mark.parametrize("pgr", [1, 2])
def test_halfplr_pap_supports_tail_capable_solution(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr, pgr
):
    sol, out = _derive(
        gfx1250_iim,
        assembler,
        capsys,
        HalfPLR=half_plr,
        PrefetchGlobalRead=pgr,
        PrefetchAcrossPersistent=1,
        StreamKForceDPOnly=1,
        AssertSummationElementMultiple=32,
    )
    assert sol.get("Valid") is True, f"expected tail-capable accept, rejected with: {out!r}"


# ---------------------------------------------------------------------------
# Guard 1: HalfPLR + PrefetchAcrossPersistent outside the narrowly validated
# StreamK=3 + StreamKForceDPOnly=1 path -> rejected.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("half_plr", [1, 2, 3])
def test_halfplr_pap_rejects_without_force_dp_only(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr
):
    # Same knobs as the accept test above with StreamKForceDPOnly flipped to 0:
    # only the DP-only handoff has been validated for the out-of-line PAP block.
    sol, out = _derive(
        gfx1250_iim,
        assembler,
        capsys,
        HalfPLR=half_plr,
        PrefetchAcrossPersistent=1,
        StreamKForceDPOnly=0,
        AssertSummationElementMultiple=256,
    )
    assert sol.get("Valid") is False
    assert "HalfPLR + PrefetchAcrossPersistent requires DataParallel/StaticGrid" in out


@pytest.mark.parametrize("streamk", [1, 2])
def test_halfplr_pap_rejects_retired_streamk_modes(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, streamk
):
    # Retired modes fail at input normalization before HalfPLR/PAP derivation.
    with pytest.raises(ValueError, match="modes 1 and 2 are retired"):
        _derive(
            gfx1250_iim,
            assembler,
            capsys,
            PrefetchAcrossPersistent=1,
            StreamK=streamk,
            AssertSummationElementMultiple=256,
        )


def test_halfplr_pap_is_cleared_without_streamk(
    _gp_gfx1250, gfx1250_iim, assembler, capsys
):
    # StreamK=0 drops PrefetchAcrossPersistent with the other StreamK settings, so
    # HalfPLR stays valid and no PAP code is generated.
    sol, out = _derive(
        gfx1250_iim,
        assembler,
        capsys,
        PrefetchAcrossPersistent=1,
        StreamK=0,
        GlobalSplitU=1,
        AssertSummationElementMultiple=256,
    )
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol.get("PrefetchAcrossPersistent") == 0


# ---------------------------------------------------------------------------
# Guard 2: HalfPLR + StreamK + ScheduleIterAlg != 4 -> rejected.
# ---------------------------------------------------------------------------
def test_halfplr_streamk_rejects_non_stinkytofu_sia(
    _gp_gfx1250, gfx1250_iim, assembler, capsys
):
    # SIA=0 is otherwise legal for HalfPLR (SIA in {0,4}); it is only the
    # StreamK combination that pins it to 4.
    sol, out = _derive(gfx1250_iim, assembler, capsys, ScheduleIterAlg=0)
    assert sol.get("Valid") is False
    assert "HalfPLR with persistence requires ScheduleIterAlg = 4" in out


# ---------------------------------------------------------------------------
# Guard 3: HalfPLR + UseSubtileImpl -> rejected.
# ---------------------------------------------------------------------------
def test_halfplr_rejects_use_subtile_impl(
    _gp_gfx1250, gfx1250_iim, assembler, capsys
):
    sol, out = _derive(gfx1250_iim, assembler, capsys, UseSubtileImpl=True)
    assert sol.get("Valid") is False
    assert "HalfPLR is not supported with UseSubtileImpl" in out


# ---------------------------------------------------------------------------
# HalfPLR + TDMFuse=1 at a divergent pair: TDMFuse=1 sets no limit of its own any
# more (the single-buffered fill relocation leaves HalfPLR's last-trip masks at the
# head of the early fill set), but this persistent shape stays refused by the
# divergent-LDS rule: the two groups' LDS strides differ, so the persistent tail
# cannot normalize LDS to buffer 0.
# ---------------------------------------------------------------------------
def test_halfplr_tdmfuse1_divergent_pair_is_refused_only_by_the_persistent_lds_rule(
    _gp_gfx1250, gfx1250_iim, assembler, capsys
):
    sol, out = _derive(
        gfx1250_iim,
        assembler,
        capsys,
        TDMFuse=1,
        PrefetchGlobalReadA=1,
        PrefetchGlobalReadB=2,
        mi=[16, 16, 128, 1, 1, 2, 16, 2, 2],
        WorkGroup=[32, 4, 1],
        MXScaleFormat="InMemorySwizzle",
        LDSTrInst=True,
        ProblemType={
            "MacDataTypeA": "F8",
            "MacDataTypeB": "F4",
            "DestDataType": "s",
            "MXBlockA": 32,
            "MXBlockB": 32,
            "DataTypeMXSA": "E8",
            "DataTypeMXSB": "E8",
        },
    )
    assert sol.get("Valid") is False
    assert "TDMFuse=1 requires HalfPLR=0 at a divergent decoupled pair" not in out, out
    assert "the persistent tail cannot normalize LDS to buffer 0" in out, out


# ---------------------------------------------------------------------------
# HalfPLR + LRVW > MIInputPerThread
# ---------------------------------------------------------------------------
_FP32_TN = {
    "mi": [16, 16, 4, 1, 1, 2, 2, 2, 2],
    "DepthU": 64,
    "ProblemType": {
        "DataType": "S",
        "DestDataType": "S",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": False,
    },
}


@pytest.mark.parametrize("half_plr", [1, 2, 3])
def test_halfplr_caps_auto_local_read_vector_width(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr
):
    sol, out = _derive(
        gfx1250_iim, assembler, capsys, HalfPLR=half_plr, **copy.deepcopy(_FP32_TN)
    )
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    for tc, bit in (("A", 1), ("B", 2)):
        if half_plr & bit:
            assert sol[f"LocalReadVectorWidth{tc}"] == sol[f"MIInputPerThread{tc}"]


@pytest.mark.parametrize("half_plr, tc", [(1, "A"), (2, "B")])
def test_halfplr_rejects_explicit_wide_local_read(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr, tc
):
    # An explicit width bypasses the auto-width cap, so it has to be rejected.
    sol, out = _derive(
        gfx1250_iim,
        assembler,
        capsys,
        HalfPLR=half_plr,
        LocalReadVectorWidth=4,
        **copy.deepcopy(_FP32_TN),
    )
    assert sol.get("Valid") is False
    assert (
        f"HalfPLR{tc} does not support coalesced local reads "
        f"(LocalReadVectorWidth{tc}=4 > MIInputPerThread{tc}=2)"
    ) in out


# ---------------------------------------------------------------------------
# Guard 5: HalfPLR + a >2-byte datatype (e.g. F32) without LDSTr -> accepted
# with the local-read width capped.
#
# Regression test for the IndexError crash reproduced from
# ``tensilelite/Tests/common/ductile/gfx1250/f32_tt_batched.yaml`` (DataType=S /
# F32, TT, HalfPLR=[0,1,2,3], LDSTrInst=True but enableLDSTr can never be True
# for a 4-byte MacDataType -- isLDSTrEnabled has no arm for numBytes > 2).
# getHalfPLRGroups() only exposes a 2-element sliding window of HalfPLR's 3
# rotating half-vgpr-groups; the "without enableLDSTr" local-read codegen path
# (Components/LocalRead.py) generates offsets across the full double-buffered
# span, which for wide (>2-byte) datatypes can reach a full extra block and
# index past that 2-element window (``vgprGroups[gIdx]`` with gIdx == 2),
# raising IndexError during KernelWriter. The offset only reaches the third
# group when the auto LocalReadVectorWidth exceeds MIInputPerThread and one
# local read coalesces two K iterations, so capping the width keeps the read
# inside the 2-group window instead of rejecting every wide datatype.
#
# narrower (<=2-byte) non-LDSTr HalfPLR configs that pack via UnrollMajorLDS
# alone (e.g. the pure-F8 TN base solution in this module, asserted ACCEPTED
# above by ``test_halfplr_streamk_sk3_sia4_is_accepted``) are unaffected and
# must remain accepted -- this is the over-rejection guard for this fix.
#
# TT (TransposeA=TransposeB=True) makes UnrollMajorLDSA=True (A packs fine)
# but UnrollMajorLDSB=False, so HalfPLRB alone (half_plr in {2,3}) is already
# rejected by the pre-existing "does not support packing" guard above --
# unrelated to this fix. Only half_plr=1 (A-only, the actual
# f32_tt_batched.yaml crash shape: UnrollMajorLDSA=True, enableLDSTrA=False,
# numBytesA=4) exercises the cap.
# ---------------------------------------------------------------------------
def test_halfplr_f32_tt_without_ldstr_caps_local_read_vector_width(
    _gp_gfx1250, gfx1250_iim, assembler, capsys
):
    sol, out = _derive(
        gfx1250_iim,
        assembler,
        capsys,
        HalfPLR=1,
        LDSTrInst=False,
        mi=_FP32_TN["mi"],
        DepthU=_FP32_TN["DepthU"],
        ProblemType={
            "DataType": "S",
            "DestDataType": "S",
            "ComputeDataType": "s",
            "HighPrecisionAccumulate": False,
            "TransposeA": True,
            "TransposeB": True,
        },
    )
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["LocalReadVectorWidthA"] == sol["MIInputPerThreadA"]


@pytest.mark.parametrize("half_plr", [2, 3])
def test_halfplr_b_side_f32_tt_rejected_by_packing_guard(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr
):
    sol, out = _derive(
        gfx1250_iim,
        assembler,
        capsys,
        HalfPLR=half_plr,
        LDSTrInst=False,
        ProblemType={
            "DataType": "S",
            "DestDataType": "S",
            "ComputeDataType": "s",
            "HighPrecisionAccumulate": False,
            "TransposeA": True,
            "TransposeB": True,
        },
    )
    assert sol.get("Valid") is False
    assert "Currently HalfPLR does not support packing" in out


# ---------------------------------------------------------------------------
# Generic HalfPLR restrictions, each reached by flipping one knob on the
# StreamK base above.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "half_plr, mi",
    [
        (1, [16, 16, 128, 1, 1, 1, 2, 2, 2]),  # odd MIWaveTileA
        (2, [16, 16, 128, 1, 1, 2, 1, 2, 2]),  # odd MIWaveTileB
    ],
)
def test_halfplr_rejects_odd_wave_tile(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr, mi
):
    sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=half_plr, mi=mi)
    assert sol.get("Valid") is False
    assert "HalfPLR does not support odd WaveTile" in out


def test_halfplr_rejects_unsupported_schedule_iter_alg(
    _gp_gfx1250, gfx1250_iim, assembler, capsys
):
    # Only SIA 0 and 4 (which maps to _ScheduleIterAlg=0) are supported.
    sol, out = _derive(gfx1250_iim, assembler, capsys, ScheduleIterAlg=3)
    assert sol.get("Valid") is False
    assert "Currently HalfPLR only supports SIA = 0 or 4" in out


def test_halfplr_rejects_inner_unroll(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    # Double DepthU so LoopIters stays > 1 and the earlier HalfPLR check passes.
    sol, out = _derive(gfx1250_iim, assembler, capsys, InnerUnroll=2, DepthU=512)
    assert sol.get("Valid") is False
    assert "Currently HalfPLR only supports InnerUnroll = 1" in out


# ---------------------------------------------------------------------------
# DataParallel. These replace the former GPU config
# Tests/common/gemm/gfx12/streamk_hplr_xfail.yaml, a DataParallel config that
# was expected to fail because none of its solutions is valid: every fork is
# refused by one of the two guards below. A config that generates no kernel
# tests nothing on hardware, so the refusals are pinned here instead.
# ---------------------------------------------------------------------------
def _derive_data_parallel(gfx1250_iim, assembler, capsys, **overrides):
    return _derive(gfx1250_iim, assembler, capsys, StreamKForceDPOnly=1, **overrides)


def test_halfplr_data_parallel_base_is_accepted(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """The base the two refusals below start from is a valid DataParallel solution."""
    sol, out = _derive_data_parallel(gfx1250_iim, assembler, capsys)
    assert sol.get("Valid") is True, out
    assert sol["TileProcessingStrategy"] == "DataParallel"


@pytest.mark.parametrize("half_plr", [1, 2])
def test_halfplr_data_parallel_rejects_unsupported_schedule_iter_alg(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr
):
    sol, out = _derive_data_parallel(gfx1250_iim, assembler, capsys, HalfPLR=half_plr, ScheduleIterAlg=3)
    assert sol.get("Valid") is False
    assert "Currently HalfPLR only supports SIA = 0 or 4" in out


@pytest.mark.parametrize(
    "half_plr, mi",
    [
        (1, [16, 16, 128, 1, 1, 1, 2, 2, 2]),  # odd MIWaveTileA
        (2, [16, 16, 128, 1, 1, 2, 1, 2, 2]),  # odd MIWaveTileB, as in the former config
    ],
)
def test_halfplr_data_parallel_rejects_odd_wave_tile(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr, mi
):
    sol, out = _derive_data_parallel(gfx1250_iim, assembler, capsys, HalfPLR=half_plr, mi=mi)
    assert sol.get("Valid") is False
    assert "HalfPLR does not support odd WaveTile" in out


@pytest.mark.parametrize("half_plr", [1, 2])
def test_former_hplr_xfail_config_solution_is_rejected(
    _gp_gfx1250, gfx1250_iim, assembler, capsys, half_plr
):
    """The solution the former config asked for: fp16 NN, MIWaveTile [2, 1], ScheduleIterAlg 3."""
    sol, out = _derive_data_parallel(
        gfx1250_iim, assembler, capsys,
        ProblemType={"DataType": "h", "DestDataType": "h", "TransposeA": False},
        mi=[16, 16, 32, 1, 1, 2, 1, 1, 2], DepthU=64, LDSTrInst=True,
        HalfPLR=half_plr, ScheduleIterAlg=3)
    assert sol.get("Valid") is False
    assert ("Currently HalfPLR only supports SIA = 0 or 4" in out
            or "HalfPLR does not support odd WaveTile" in out), out
