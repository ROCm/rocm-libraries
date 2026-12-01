################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
################################################################################
"""Unit tests for tensilelite.Components.DecouplePGR."""
import copy
import itertools
import re
from contextlib import contextmanager
import types

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.Components import DecouplePGR as DP
from tensilelite.Components import TDMFuse as TF
from tensilelite.Components.DecouplePGR import (
    _asDataType,
    _ldsAlignedBytes,
    _macroTileFromState,
    DCP_MAX_LDS_BLOCKS_DIVERGENT,
    DCP_THICK_GATE_TOKENS,
    dcpThickGateFromTokenPasses,
    decoupledSingleBuffered,
    decoupledThickGateRelaxation,
    decouplePGRBlocks,
    decouplePGRLdsBytesEstimate,
    divergentPairUnsupportedReason,
    equalPairDegeneratesToScalar,
    ldsBlocksForPgrLevel,
    macroTileFromMatrixInstruction,
    PGR_SPECIAL_AUTO,
    pgrAutoPairCandidates,
    pgrAutoPairRanking,
    pgrAutoPairRequested,
    pgrSpecialValueRejectReason,
    resolvePrefetchGlobalReadSpecialValues,
    tdmWaveIssueOrder,
)
from tensilelite.Components.TDMFuse import TDM_FUSE_GROUPING, TDM_GROUPS, tdmGrouping, tdmSeparateABDescriptors
from toolchain_test_helpers import shared_isa_info_map_or_skip

pytestmark = pytest.mark.unit


def pgrAutoPairSelectMaxLds(pgr, state, problemType=None, fixedA=None, fixedB=None):
    """Head of the ranking. Production reads the whole ranking; only tests want one."""
    ranking = pgrAutoPairRanking(pgr, state, problemType, fixedA=fixedA, fixedB=fixedB)
    return ranking[0] if ranking else None


# ---------------------------------------------------------------------------
# Helpers (no Solution / toolchain)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("level, blocks", [(0, 1), (1, 1), (2, 2), (3, 3), (4, 4)])
def test_lds_blocks_for_pgr_level(level, blocks):
    assert ldsBlocksForPgrLevel(level) == blocks


@pytest.mark.parametrize(
    "pgr, pgrA, pgrB, expected",
    [
        (2, None, None, (False, 2, 2)),
        (0, 0, 0, (True, 1, 1)),
        (1, 1, 1, (True, 1, 1)),
        (2, 2, 2, (True, 2, 2)),
        (2, 1, 2, (True, 1, 2)),
        (2, 2, 1, (True, 2, 1)),
        (2, 0, 2, (True, 1, 2)),
        (2, 2, 0, (True, 2, 1)),
    ],
)
def test_decouple_pgr_blocks(pgr, pgrA, pgrB, expected):
    ks = {"PrefetchGlobalRead": pgr}
    if pgrA is not None:
        ks["PrefetchGlobalReadA"] = pgrA
    if pgrB is not None:
        ks["PrefetchGlobalReadB"] = pgrB
    assert decouplePGRBlocks(ks) == expected


@pytest.mark.parametrize(
    "pgrA, pgrB, single",
    [(1, 2, True), (2, 1, True), (0, 2, True), (0, 0, False), (1, 1, False), (0, 1, False), (2, 2, False)],
)
def test_decoupled_single_buffered(pgrA, pgrB, single):
    ks = {"PrefetchGlobalRead": max(pgrA, pgrB), "PrefetchGlobalReadA": pgrA, "PrefetchGlobalReadB": pgrB}
    assert decoupledSingleBuffered(ks) is single


def test_legacy_solution_is_not_decoupled():
    assert decoupledSingleBuffered({"PrefetchGlobalRead": 2}) is False


def _divergentSolution(**overrides):
    ks = {
        "PrefetchGlobalRead": 1,
        "PrefetchGlobalReadA": 1,
        "PrefetchGlobalReadB": 2,
        "ScheduleIterAlg": 4,
        "PrefetchLocalRead": 1,
        "NumWaves": 4,
        "DepthU": 512,
        "LocalSplitU": 1,
        "InnerUnroll": 1,
        "MatrixInstK": 128,
        "EnableMatrixInstruction": True,
        "ClusterLocalRead": 1,
        "ForceUnrollSubIter": False,
    }
    ks.update(overrides)
    ks.setdefault("_ScheduleIterAlg", 0 if ks["ScheduleIterAlg"] == 4 else ks["ScheduleIterAlg"])
    return ks


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, None),
        ({"PrefetchGlobalReadB": 3}, "divergent pairs support at most two LDS blocks per tensor"),
        ({"ScheduleIterAlg": 3}, "ScheduleIterAlg=4"),
        ({"PrefetchLocalRead": 0}, "PrefetchLocalRead=0 leaves no late-fill slot"),
        ({"PrefetchLocalRead": 4}, "is a multiple of LoopIters=4"),
        ({"PrefetchLocalRead": 8}, "is a multiple of LoopIters=4"),
        # KernelWriter asserts on numItersPLR unconditionally, so neither of
        # these user-settable keys may narrow the rejection.
        ({"PrefetchLocalRead": 4, "ClusterLocalRead": 0}, "is a multiple of LoopIters=4"),
        ({"PrefetchLocalRead": 4, "ForceUnrollSubIter": True},
         "is a multiple of LoopIters=4"),
        ({"NumWaves": 1}, "NumWaves > 1"),
    ],
)
def test_divergent_pair_unsupported_reason(overrides, expected):
    reason = divergentPairUnsupportedReason(_divergentSolution(**overrides))
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


@pytest.mark.parametrize("scheduleIterAlg, accepted", [(0, False), (1, False), (2, False), (3, False), (4, True)])
def test_divergent_pair_follows_derived_schedule_iter_alg(scheduleIterAlg, accepted):
    reason = divergentPairUnsupportedReason(_divergentSolution(ScheduleIterAlg=scheduleIterAlg))
    if accepted:
        assert reason is None
    else:
        assert reason is not None and "ScheduleIterAlg" in reason


@pytest.mark.parametrize(
    "pgrA, pgrB, oneLdsBuffer, degenerates",
    [
        (2, 2, 0, True), (2, 2, -1, True), (2, 2, None, True), (2, 2, 1, True),
        (0, 0, 0, True), (0, 0, 1, True), (1, 1, 0, True), (1, 1, 1, True),
        (3, 3, 0, True), (1, 2, 0, False), (1, 2, 1, False),
    ],
)
def test_equal_pair_degenerates_to_scalar(pgrA, pgrB, oneLdsBuffer, degenerates):
    ks = {"PrefetchGlobalRead": max(pgrA, pgrB), "PrefetchGlobalReadA": pgrA, "PrefetchGlobalReadB": pgrB}
    if oneLdsBuffer is not None:
        ks["1LDSBuffer"] = oneLdsBuffer
    assert equalPairDegeneratesToScalar(ks) is degenerates


@pytest.mark.parametrize(
    "depthU, prefetchLocalRead, rejected",
    [(512, 1, False), (512, 4, True), (256, 2, True), (128, 1, True)],
)
def test_prefetch_local_read_below_loop_iters(depthU, prefetchLocalRead, rejected):
    reason = divergentPairUnsupportedReason(
        _divergentSolution(DepthU=depthU, PrefetchLocalRead=prefetchLocalRead))
    if rejected:
        assert reason is not None and "LoopIters" in reason
    else:
        assert reason is None


@pytest.mark.parametrize("pgr, expected", [
    (5, [(5, 5), (4, 4), (3, 3), (2, 2), (2, 1), (1, 2)]),
    (2, [(2, 2), (2, 1), (1, 2)]),
    (1, []),
    (0, []),
])
def test_pgr_auto_pair_candidates(pgr, expected):
    assert pgrAutoPairCandidates(pgr) == expected
    assert (0, 0) not in expected
    assert (1, 1) not in expected
    assert (0, 1) not in expected
    assert (1, 0) not in expected


@pytest.mark.parametrize("pgrA, pgrB, clause", [
    (-1, None, "both be set or both omitted"),
    (0, None, "both be set or both omitted"),
    (1, None, "both be set or both omitted"),
    (2, None, "both be set or both omitted"),
    (None, 2, "both be set or both omitted"),
    (None, -1, "both be set or both omitted"),
])
def test_pgr_special_value_reject_reason(pgrA, pgrB, clause):
    reason = pgrSpecialValueRejectReason(pgrA, pgrB)
    assert reason is not None and clause in reason


@pytest.mark.parametrize("pgrA, pgrB", [
    (None, None), (0, 0), (1, 1), (-1, -1), (1, 2), (2, 1), (0, 2), (2, 0), (2, 2),
])
def test_pgr_special_value_accepts_equal_sentinels_and_real_pairs(pgrA, pgrB):
    assert pgrSpecialValueRejectReason(pgrA, pgrB) is None


_F8F4_PROBLEM_TYPE = {
    "MacDataTypeA": DataType("F8"),
    "MacDataTypeB": DataType("F4"),
    "MXBlockA": 32,
    "MXBlockB": 32,
}


@pytest.mark.parametrize("mi, expected", [
    # MatrixInstB == 1: MIBlockBM is 1 and MIWaveGroup is (mi[7], mi[8]), which is
    # the only case the old mi[0]*mi[5]*mi[7] / mi[1]*mi[6]*mi[8] shortcut got right.
    ([16, 16, 128, 1, 1, 1, 32, 4, 1], (64, 512)),
    ([16, 16, 128, 1, 1, 2, 8, 2, 2], (64, 256)),
    # MatrixInstB > 1: the blocks are distributed into MIBlockBM first and
    # MIWaveGroup follows, so the shortcut under-reported MacroTile1. These are
    # the shapes it got wrong.
    ([32, 32, 1, 2, 1, 4, 1, 2, 2], (256, 128)),
    ([16, 16, 32, 4, 1, 2, 2, 2, 2], (64, 256)),
    ([16, 16, 64, 2, 1, 4, 2, 2, 2], (128, 128)),
])
def test_macro_tile_from_matrix_instruction(mi, expected):
    assert macroTileFromMatrixInstruction(mi, 32) == expected


def test_macro_tile_from_matrix_instruction_needs_a_wavefront_size():
    assert macroTileFromMatrixInstruction([16, 16, 128, 1, 1, 1, 32, 4, 1], None) is None


def _autoSelectState(**overrides):
    state = {
        "PrefetchGlobalRead": 2,
        "DepthU": 256,
        # WavefrontSize is required: MacroTile is derived from the MI geometry,
        # and the wavefront size enters that derivation. Auto-selection rejects
        # rather than guessing when it is missing.
        "WavefrontSize": 32,
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 8, 2, 2],
        "MaxLDS": 327680,
        "ProblemType": _F8F4_PROBLEM_TYPE,
    }
    state.update(overrides)
    return state


def test_pgr_auto_select_max_lds_prunes_lds():
    state = _autoSelectState(
        PrefetchGlobalRead=4,
        MatrixInstruction=[16, 16, 128, 1, 1, 1, 32, 4, 1],
        MaxLDS=50000,
    )
    assert pgrAutoPairSelectMaxLds(4, state, _F8F4_PROBLEM_TYPE) is None


def test_pgr_auto_select_max_lds_pair():
    assert pgrAutoPairSelectMaxLds(2, _autoSelectState(), _F8F4_PROBLEM_TYPE) == (2, 2)


def test_pgr_auto_select_max_lds_picks_higher_usage_divergent_pair():
    selected = pgrAutoPairSelectMaxLds(2, _autoSelectState(MaxLDS=90000), _F8F4_PROBLEM_TYPE)
    assert selected == (1, 2)


def test_resolve_auto_picks_max_lds_pair():
    state = _autoSelectState(PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1)
    assert resolvePrefetchGlobalReadSpecialValues(state) is None
    assert (state["PrefetchGlobalReadA"], state["PrefetchGlobalReadB"]) == (2, 2)


@pytest.mark.parametrize("pgr", [0, 1])
def test_resolve_auto_below_two_drops_per_tensor_keys(pgr):
    state = {"PrefetchGlobalRead": pgr, "PrefetchGlobalReadA": -1, "PrefetchGlobalReadB": -1}
    assert resolvePrefetchGlobalReadSpecialValues(state) is None
    assert "PrefetchGlobalReadA" not in state
    assert "PrefetchGlobalReadB" not in state
    assert state["PrefetchGlobalRead"] == pgr


@pytest.mark.parametrize("pgrA, pgrB", [(-1, -1), (-1, 2), (2, -1)])
def test_resolve_auto_rejects_auto_depthu(pgrA, pgrB):
    state = _autoSelectState(DepthU=-1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    reason = resolvePrefetchGlobalReadSpecialValues(state)
    assert reason is not None and "needs a concrete DepthU" in reason
    # Left unresolved, so no later rule reads a level the LDS search never ranked.
    assert (state["PrefetchGlobalReadA"], state["PrefetchGlobalReadB"]) == (pgrA, pgrB)


@pytest.mark.parametrize("pgr", [0, 1])
def test_resolve_auto_below_two_degenerates_under_auto_depthu(pgr):
    state = _autoSelectState(DepthU=-1, PrefetchGlobalRead=pgr,
                             PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1)
    assert resolvePrefetchGlobalReadSpecialValues(state) is None
    assert "PrefetchGlobalReadA" not in state
    assert "PrefetchGlobalReadB" not in state
    assert state["PrefetchGlobalRead"] == pgr


@pytest.mark.parametrize("pgrA, pgrB", [(0, 0), (1, 1)])
def test_resolve_leaves_equal_pair_for_scalar_degeneration(pgrA, pgrB):
    state = {"PrefetchGlobalRead": 2, "PrefetchGlobalReadA": pgrA, "PrefetchGlobalReadB": pgrB}
    assert resolvePrefetchGlobalReadSpecialValues(state) is None
    assert (state["PrefetchGlobalReadA"], state["PrefetchGlobalReadB"]) == (pgrA, pgrB)


def test_resolve_bare_scalar_auto_is_not_a_pair_request():
    state = _autoSelectState(PrefetchGlobalRead=-1)
    assert resolvePrefetchGlobalReadSpecialValues(state) is None
    assert "PrefetchGlobalReadA" not in state
    assert "PrefetchGlobalReadB" not in state
    assert decouplePGRBlocks(state) == (False, 1, 1)


def test_scalar_prefetch_global_read_does_not_accept_auto():
    assert PGR_SPECIAL_AUTO not in validParameters["PrefetchGlobalRead"]
    assert PGR_SPECIAL_AUTO in validParameters["PrefetchGlobalReadA"]
    assert PGR_SPECIAL_AUTO in validParameters["PrefetchGlobalReadB"]


# ---------------------------------------------------------------------------
# One-sided auto: -1 vs a pinned depth.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fixedA, fixedB, expected", [
    (None, 1, (2, 1)),
    (None, 2, (2, 2)),
    (1, None, (1, 2)),
    (2, None, (2, 2)),
])
def test_pgr_auto_select_honours_a_pinned_side(fixedA, fixedB, expected):
    selected = pgrAutoPairSelectMaxLds(2, _autoSelectState(), _F8F4_PROBLEM_TYPE,
                                       fixedA=fixedA, fixedB=fixedB)
    assert selected == expected


def test_pgr_auto_select_pinned_side_still_ranks_by_lds():
    assert pgrAutoPairSelectMaxLds(2, _autoSelectState(), _F8F4_PROBLEM_TYPE,
                                   fixedB=2) == (2, 2)
    assert pgrAutoPairSelectMaxLds(2, _autoSelectState(MaxLDS=90000), _F8F4_PROBLEM_TYPE,
                                   fixedB=2) == (1, 2)


def test_pgr_auto_select_pinned_side_with_no_candidate_is_none():
    assert pgrAutoPairSelectMaxLds(2, _autoSelectState(), _F8F4_PROBLEM_TYPE,
                                   fixedB=0) is None


@pytest.mark.parametrize("pgrA, pgrB, expected", [
    (-1, 1, (2, 1)),
    (1, -1, (1, 2)),
    (-1, 2, (2, 2)),
    (2, -1, (2, 2)),
])
def test_resolve_one_sided_auto_searches_the_minus_one_side(pgrA, pgrB, expected):
    state = _autoSelectState(PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert resolvePrefetchGlobalReadSpecialValues(state) is None
    assert (state["PrefetchGlobalReadA"], state["PrefetchGlobalReadB"]) == expected


def test_resolve_one_sided_auto_raises_the_ceiling_to_the_pinned_depth():
    state = _autoSelectState(PrefetchGlobalRead=0, PrefetchGlobalReadA=-1,
                             PrefetchGlobalReadB=2)
    assert resolvePrefetchGlobalReadSpecialValues(state) is None
    assert (state["PrefetchGlobalReadA"], state["PrefetchGlobalReadB"]) == (2, 2)


@pytest.mark.parametrize("pgrA, pgrB, heldTc", [(-1, 1, "B"), (1, -1, "A")])
def test_resolve_one_sided_auto_rejects_when_nothing_fits(pgrA, pgrB, heldTc):
    state = _autoSelectState(MaxLDS=1024, PrefetchGlobalReadA=pgrA,
                             PrefetchGlobalReadB=pgrB)
    reason = resolvePrefetchGlobalReadSpecialValues(state)
    assert reason is not None
    assert "no LDS-feasible pair" in reason
    assert "PrefetchGlobalRead%s held at" % heldTc in reason


@pytest.mark.parametrize("pgrA, pgrB, expected", [(-1, 1, (True, 2, 1)), (1, -1, (True, 1, 2))])
def test_one_sided_auto_reaches_decouple_pgr_blocks(pgrA, pgrB, expected):
    state = _autoSelectState(PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert resolvePrefetchGlobalReadSpecialValues(state) is None
    assert decouplePGRBlocks(state) == expected


def _problemType(macA, macB, mxA=0, mxB=0):
    return {
        "MacDataTypeA": DataType(macA),
        "MacDataTypeB": DataType(macB),
        "MXBlockA": mxA,
        "MXBlockB": mxB,
    }


def test_pgr_auto_select_uses_element_size_not_f8f4_default():
    mi = [16, 16, 128, 1, 1, 2, 8, 2, 2]
    maxLds = 120000
    f8f4 = _autoSelectState(MaxLDS=maxLds, MatrixInstruction=mi, ProblemType=_problemType("F8", "F4", 32, 32))
    f8f8 = _autoSelectState(MaxLDS=maxLds, MatrixInstruction=mi, ProblemType=_problemType("F8", "F8", 32, 32))
    f16 = _autoSelectState(MaxLDS=maxLds, MatrixInstruction=mi, ProblemType=_problemType("H", "H"))
    assert pgrAutoPairSelectMaxLds(2, f8f4, f8f4["ProblemType"]) == (2, 2)
    assert pgrAutoPairSelectMaxLds(2, f8f8, f8f8["ProblemType"]) == (2, 1)
    assert pgrAutoPairSelectMaxLds(2, f16, f16["ProblemType"]) is None


def test_pgr_auto_select_without_type_rejects_rather_than_guessing():
    state = _autoSelectState(MaxLDS=90000, ProblemType={})
    assert pgrAutoPairSelectMaxLds(2, state, {}) is None


def _realMacA(dt):
    if dt.isFloat8BFloat8():
        return DataType("F8")
    if dt.isBFloat8Float8():
        return DataType("B8")
    if dt.isFloat8BFloat8_fnuz():
        return DataType("F8N")
    if dt.isBFloat8Float8_fnuz():
        return DataType("B8N")
    return dt


def _realMacB(dt):
    if dt.isFloat8BFloat8():
        return DataType("B8")
    if dt.isBFloat8Float8():
        return DataType("F8")
    if dt.isFloat8BFloat8_fnuz():
        return DataType("B8N")
    if dt.isBFloat8Float8_fnuz():
        return DataType("F8N")
    return dt


def _validGemmAB():
    import ast
    import tensilelite.Common.DataType as dataTypeMod
    from pathlib import Path
    src = Path(dataTypeMod.__file__).resolve().parents[1] / "SolutionStructs" / "Problem.py"
    tree = ast.parse(src.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_validGEMMTypes":
                    return [(a, b) for a, b, _to, _tc in ast.literal_eval(node.value)]
    raise RuntimeError("could not find _validGEMMTypes in Problem.py")


def _calcLdsNumBytesAB(mac, bpe, depthU, macroTile):
    align = 64 if mac.is6bitFloat() else int(64 / mac.numRegisters())
    raw = int(depthU * macroTile * bpe)
    return (raw + align - 1) // align * align


def _usesMx(mac):
    return mac.isFloat4() or mac.is6bitFloat() or mac.is8bitFloat()


def test_as_data_type_accepts_every_problem_name_form():
    for props in DataType.properties:
        dt = DataType(props["char"])
        expected = dt.numBytes()
        assert _asDataType(props["char"]).numBytes() == expected
        assert _asDataType(props["char"].lower()).numBytes() == expected
        assert _asDataType(dt).numBytes() == expected
        assert _asDataType(dt.value).numBytes() == expected
        assert _asDataType(props["enum"]).numBytes() == expected
    assert _asDataType(None) is None
    assert _asDataType("not-a-type") is None


def test_dryrun_all_problem_gemm_types():
    depthU, mt0, mt1 = 256, 64, 256
    pairs = list(_validGemmAB())
    for props in DataType.properties:
        pairs.append((props["char"], props["char"]))
    unique = list(dict.fromkeys(pairs))

    failures = []
    for charA, charB in unique:
        macA = _realMacA(DataType(charA))
        macB = _realMacB(DataType(charB))
        mxCases = [(0, 0)]
        if _usesMx(macA) or _usesMx(macB):
            mxCases.append((32 if _usesMx(macA) else 0, 32 if _usesMx(macB) else 0))
        for mxA, mxB in mxCases:
            for convert in (False, True):
                pt = {
                    "MacDataTypeA": macA, "MacDataTypeB": macB,
                    "DataTypeA": macA, "DataTypeB": macB,
                    "MXBlockA": mxA, "MXBlockB": mxB,
                }
                ks = {
                    "DepthU": depthU, "MacroTile0": mt0, "MacroTile1": mt1,
                    "PrefetchGlobalRead": 2, "PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 2,
                    "ConvertAfterDS": convert, "ProblemType": pt,
                }
                label = "%s/%s mx=%s/%s convert=%s" % (charA, charB, mxA, mxB, convert)
                try:
                    got = (
                        _ldsAlignedBytes(ks, pt, "A", depthU, mt0),
                        _ldsAlignedBytes(ks, pt, "B", depthU, mt1),
                        _ldsAlignedBytes(ks, pt, "MXSA", depthU, mt0),
                        _ldsAlignedBytes(ks, pt, "MXSB", depthU, mt1),
                    )
                    exp = (
                        _calcLdsNumBytesAB(macA, macA.numBytes(), depthU, mt0),
                        _calcLdsNumBytesAB(macB, macB.numBytes(), depthU, mt1),
                        _calcLdsNumBytesAB(macA, 1, depthU // mxA, mt0) if mxA else 0,
                        _calcLdsNumBytesAB(macB, 1, depthU // mxB, mt1) if mxB else 0,
                    )
                    if got != exp:
                        failures.append("%s: got %s expected %s" % (label, got, exp))
                        continue
                    est = decouplePGRLdsBytesEstimate(ks, pt)
                    if est is None or est <= 0:
                        failures.append("%s: estimate %s" % (label, est))
                        continue
                    pgrAutoPairSelectMaxLds(2, dict(ks, MaxLDS=1 << 30), pt)
                except Exception as exc:
                    failures.append("%s: %s" % (label, exc))
    assert not failures, "%d failures:\n%s" % (len(failures), "\n".join(failures[:25]))


def test_convert_after_ds_uses_data_type_not_mac():
    macA, macB = DataType("F8"), DataType("F4")
    dataA, dataB = DataType("H"), DataType("H")
    pt = {
        "MacDataTypeA": macA, "MacDataTypeB": macB,
        "DataTypeA": dataA, "DataTypeB": dataB,
        "MXBlockA": 0, "MXBlockB": 0,
    }
    ks = {
        "DepthU": 256, "MacroTile0": 64, "MacroTile1": 256, "ConvertAfterDS": True,
        "PrefetchGlobalRead": 2, "PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 2,
        "ProblemType": pt,
    }
    gotA = _ldsAlignedBytes(ks, pt, "A", 256, 64)
    gotB = _ldsAlignedBytes(ks, pt, "B", 256, 256)
    expA = _calcLdsNumBytesAB(macA, dataA.numBytes(), 256, 64)
    expB = _calcLdsNumBytesAB(macB, dataB.numBytes(), 256, 256)
    assert (gotA, gotB) == (expA, expB)
    assert gotA != _calcLdsNumBytesAB(macA, macA.numBytes(), 256, 64)


# ---------------------------------------------------------------------------
# Solution wiring (gfx1250). PAP coverage is in test_PrefetchAcrossPersistent.py.
# ---------------------------------------------------------------------------
_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))


@pytest.fixture(scope="module")
def _gp_gfx1250(gfx1250_iim):
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters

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


def _derive(gfx1250_iim, assembler, capsys, **overrides):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    mi = overrides.pop("MatrixInstruction", [16, 16, 128, 1, 1, 2, 16, 2, 2])
    workGroup = overrides.pop("WorkGroup", [32, 4, 1])
    problemType = {
        "OperationType": "GEMM",
        "MacDataTypeA": "F8",
        "MacDataTypeB": "F4",
        "DataType": "F8",
        "DestDataType": "s",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "DataTypeMXSA": "E8",
        "DataTypeMXSB": "E8",
    }
    problemType.update(overrides.pop("ProblemType", {}))
    params = {
        "ProblemType": problemType,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": workGroup,
        "WavefrontSize": 32,
        "DepthU": 256,
        "MaxLDS": 327680,
        "KernelLanguage": "Assembly",
        "TDMInst": 3,
        "MXScaleFormat": "InMemorySwizzle",
        "LDSTrInst": True,
        "TDMFuse": 1,
        "TDMSplit": False,
        "PrefetchGlobalRead": 2,
        "PrefetchGlobalReadA": 1,
        "PrefetchGlobalReadB": 2,
        "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4,
        "StaggerU": 0,
        "GlobalSplitU": 1,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "InnerUnroll": 1,
        "TransposeLDS": -1,
        "LdsPadA": -1,
        "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1,
        "LdsBlockSizePerPadB": -1,
        "LdsPadMetadata": 0,
        "1LDSBuffer": 0,
        "VectorWidthA": -1,
        "VectorWidthB": -1,
        "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1,
        "GlobalReadVectorWidthB": -1,
        "LocalReadVectorWidth": -1,
        "SourceSwap": False,
        "ExpandPointerSwap": False,
        "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False,
        "WorkGroupMapping": 1,
    }
    params.update(overrides)
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problemType, workGroup, gfx1250_iim))
    sol = Solution(params, False, True, False, assembler, gfx1250_iim)
    return sol, capsys.readouterr().out


def _emitDerived(sol, assembler):
    """(errs, asm) for a derived solution. Overflow arrives as err, not an exception."""
    import shutil

    import rocisa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.create_library.run import (generateKernelObjectsFromSolutions,
                                                  processKernelSource)
    from rocisa_test_state import preserve_rocisa_kernel_state

    with preserve_rocisa_kernel_state():
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        errs, pieces = [], []
        for kernel in generateKernelObjectsFromSolutions([sol]):
            ri = rocisa.rocIsa.getInstance()
            ri.init(tuple(kernel["ISA"]),
                    shutil.which("amdclang++") or "/usr/bin/amdclang++")
            ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
            kernel.duplicate = False
            kernel["BaseName"] = getKernelFileBase(False, kernel)
            res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(),
                                      False, kernel)
            src = res.src
            if isinstance(src, (bytes, bytearray)):
                src = src.decode(errors="replace")
            pieces.append(src or "")
            errs.append(res.err)
    return errs, "\n".join(pieces)


@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_solution_accepts_divergent_pairs(_gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out


# Auto plus every real depth up to DCP_MAX_LDS_BLOCKS_DIVERGENT.
_PGR_PAIR_SPACE = list(itertools.product(
    [PGR_SPECIAL_AUTO] + list(range(DCP_MAX_LDS_BLOCKS_DIVERGENT + 1)), repeat=2))


@pytest.mark.parametrize("pgrA, pgrB", _PGR_PAIR_SPACE)
def test_derived_valid_pair_also_emits(_gp_gfx1250, gfx1250_iim, assembler, capsys,
                                       pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    if sol.get("Valid") is not True:
        assert out.strip(), "(%s, %s) was refused with no reason" % (pgrA, pgrB)
        pytest.skip("(%s, %s) refused at derivation: %s"
                    % (pgrA, pgrB, out.strip().splitlines()[-1]))
    errs, asm = _emitDerived(sol, assembler)
    warnings = [line for line in capsys.readouterr().out.splitlines()
                if "WARNING" in line]
    gate = decoupledThickGateRelaxation(sol)
    assert errs == [0] and asm, (
        "(%s, %s) derives Valid but emits err=%s with %d bytes of source: resolved "
        "pair (%s, %s), thick gate %s, _ScheduleIterAlg=%s, _StinkyTofuOptLevel=%s. %s"
        % (pgrA, pgrB, errs, len(asm), sol.get("PrefetchGlobalReadA"),
           sol.get("PrefetchGlobalReadB"),
           None if gate is None else gate.mechanism,
           sol.get("_ScheduleIterAlg"), sol.get("_StinkyTofuOptLevel"),
           warnings[-1] if warnings else "(no warning captured)"))


# A divergent pair on StreamK needs the tail LDS normalization that
# tdmResetTailLdsBuffer refuses on two block strides, so derivation refuses first.
@pytest.mark.parametrize("tdmFuse", [1])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_streamk_divergent_pair_never_derives_valid_without_emitting(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse,
                       StreamK=3, StreamKForceDPOnly=1, GlobalSplitU=0,
                       PrefetchGlobalRead=max(pgrA, pgrB),
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    if sol.get("Valid") is not True:
        assert "persistent tail cannot normalize LDS to buffer 0" in out, out
        return
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (
        "StreamK + divergent (%d, %d) derived Valid and then emitted err=%s with "
        "%d bytes of source" % (pgrA, pgrB, errs, len(asm)))


def test_solution_rejects_a_plr_that_leaves_no_late_sub_iteration(
        _gp_gfx1250, gfx1250_iim, assembler, capsys):
    """KernelWriter asserts numItersPLR unconditionally; ClusterLocalRead must not skip this reject."""
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, DepthU=128,
                       ClusterLocalRead=0, PrefetchGlobalRead=2,
                       PrefetchGlobalReadA=1, PrefetchGlobalReadB=2)
    assert sol.get("Valid") is False, out
    assert "is a multiple of LoopIters=1" in out, out


@pytest.mark.parametrize(
    "overrides, clause",
    [
        ({"ProblemType": {"Sparse": 1}}, "Sparse is not supported"),
        ({"1LDSBuffer": 1}, "1LDSBuffer=1 allows one LDS block per tensor"),
        ({"PrefetchGlobalRead": 1, "PrefetchGlobalReadA": 0, "PrefetchGlobalReadB": 1},
         "leave both tensors on one LDS block"),
        ({"PrefetchGlobalRead": 1, "PrefetchGlobalReadA": 1, "PrefetchGlobalReadB": 0},
         "leave both tensors on one LDS block"),
        ({"ScheduleIterAlg": 3}, "needs ScheduleIterAlg=4"),
        ({"ScheduleIterAlg": 0}, "needs ScheduleIterAlg=4"),
    ],
)
def test_solution_rejects_unsupported_decoupled_pgr(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, overrides, clause):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **overrides)
    assert sol.get("Valid") is False
    assert clause in out


def test_solution_cluster_allows_equal_pgr(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, ClusterDim=[2, 1],
                       PrefetchGlobalReadA=2, PrefetchGlobalReadB=2)
    assert sol.get("Valid") is True, out
    assert sol["InternalSupportParams"]["SupportUserGSU"] is True


# The double-buffered tensor's axis: ClusterDim[0] peers share B, ClusterDim[1] peers share A.
_THICK_AXIS_CLUSTERS = [(1, 2, [2, 1]), (1, 2, [4, 1]), (2, 1, [1, 2]), (2, 1, [1, 4])]
_CLUSTER_ARMS = [(0, 4), (1, 0), (1, 4), (2, 0), (2, 4), (3, 0), (3, 4)]
# MXSA is live here, so A single-buffered at TDMFuse 3 is rejected under a cluster.
_THICK_AXIS_CASES = [c + arm for c in _THICK_AXIS_CLUSTERS for arm in _CLUSTER_ARMS
                     if not (c[0] < c[1] and arm[0] == 3)]


# A scale riding the other data tensor's set (TDMFuse 2/3) and that set are shared along different cluster axes.
_STASH_UNDER_A_CLUSTER = "needs ClusterDim [1, 1] while a stashed MX scale rides the other data tensor's set"
_STASH_ON_THE_DOUBLE_BUFFERED_SET = ("needs four waves at TDMFuse=%d with MX scales on both tensors when the "
                                     "double-buffered %s carries them")


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse, scheduleIterAlg", _THICK_AXIS_CASES)
def test_solution_lets_the_double_buffered_tensor_multicast(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse,
        scheduleIterAlg):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse,
                       ScheduleIterAlg=scheduleIterAlg, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    if tdmFuse == 0 or scheduleIterAlg != 4:
        clause = "needs TDMFuse 1-3" if tdmFuse == 0 else "needs ScheduleIterAlg=4"
        assert sol.get("Valid") is not True and clause in out, out
        return
    assert sol.get("Valid") is True, out
    assert sol["Multicast"] and sol["ClusterBarrier"]
    assert sol["InternalSupportParams"]["SupportUserGSU"] is True


# (PrefetchGlobalReadA, PrefetchGlobalReadB, ClusterDim, single-buffered side)
_CLUSTER_PAIRS = [(1, 2, [2, 1], "A"), (2, 1, [1, 2], "B")]


# (PrefetchGlobalReadA, PrefetchGlobalReadB, MatrixInstruction, DepthU): the single-buffered tensor
# spans all four waves, A on [4,1] and B on [1,4].
_SEGMENT_INTERLEAVE_PAIRS = [(1, 2, [16, 16, 128, 1, 1, 1, 32, 4, 1], 256),
                             (2, 1, [16, 16, 128, 1, 1, 4, 4, 1, 4], 512)]


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("tdmFuse", [1])
@pytest.mark.parametrize("pgrA, pgrB, mi, depthU", _SEGMENT_INTERLEAVE_PAIRS)
def test_divergent_segment_interleave_puts_the_single_buffered_comps_around_a_block(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, depthU, tdmFuse, clustered):
    thin, thick, first = ("A", "B", "MXSB") if pgrA < pgrB else ("B", "A", "A")
    clusterDim = ([2, 1] if thin == "A" else [1, 2]) if clustered else [1, 1]
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=mi, DepthU=depthU, TDMFuse=tdmFuse,
                       LDSTrInst=False, ClusterDim=clusterDim, LDSSegmentInterleave=1,
                       InitCIterWmma=0 if clustered else -1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    seg = sol["LDSSegInterleaveOffsets"]
    assert sol["LDSSegmentInterleave"] == 1 and seg["activeTC"] == thin
    assert all(sol["LdsOffset" + tc] == seg["ldsBase" + tc] for tc in ("A", "MXSA", "MXSB", "B")), seg
    assert sol["LdsOffsetBlk" + thick] == seg["dcpThickStride"]
    comp, jump, stride = seg["ldsBase" + first], seg["writeStrideBytes"], seg["dcpThickStride"]
    block, scales = jump - comp, seg["ldsBaseMXS" + thin]
    regions = sorted([(0, comp), (jump, jump + comp),
                      (scales, scales + sol["LdsNumElementsAlignedMXS" + thin]),
                      (comp, comp + block), (comp + stride, comp + stride + block)])
    assert all(a[1] <= b[0] for a, b in zip(regions, regions[1:])), regions
    last = seg["ldsBaseB"] + stride + sol["ldsNumBytesB"] if thick == "B" else comp + stride + block
    assert last <= sol["LdsNumBytes"] <= sol["MaxLDS"], (last, sol["LdsNumBytes"])
    assert jump // 65536 > (comp - 1) // 65536
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-2000:])


# HalfPLR halves each wave tile, so A single-buffered on [4,1] (wave tile 1 along A) takes HalfPLR 2 only.
_SEGMENT_INTERLEAVE_HALFPLR = [pair + (halfPLR,) for pair in _SEGMENT_INTERLEAVE_PAIRS
                               for halfPLR in ((2,) if pair[0] < pair[1] else (1, 2, 3))]
# A single-buffered on a wave tile of 2 along A, so it can halve A as well.
_SEGMENT_INTERLEAVE_HALFPLR += [(1, 2, [16, 16, 128, 1, 1, 2, 16, 4, 1], 512, halfPLR) for halfPLR in (1, 2, 3)]
_LR_SWAP_INIT = re.compile(r"v_add_nc_u32 v\[vgprLocalReadSwapAddr(\w+?)(?:-\d+)?\], (\d+), ")


@pytest.mark.parametrize("tdmFuse", [1])
@pytest.mark.parametrize("pgrA, pgrB, mi, depthU, halfPLR", _SEGMENT_INTERLEAVE_HALFPLR)
def test_halfplr_divergent_segment_interleave_swaps_by_the_interleaved_stride(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, depthU, halfPLR, tdmFuse):
    thin = "A" if pgrA < pgrB else "B"
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=mi, DepthU=depthU, TDMFuse=tdmFuse,
                       LDSTrInst=False, LDSSegmentInterleave=1, HalfPLR=halfPLR,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True and sol["LDSSegmentInterleave"] == 1, out
    stride = sol["LDSSegInterleaveOffsets"]["dcpThickStride"]
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-2000:])
    # Every swap, HalfPLR's tail fix-up included, xors with LocalReadSwapAddr.
    side = {"A": "A", "MXSA": "A", "B": "B", "MXSB": "B"}
    assert set(_LR_SWAP_INIT.findall(asm)) == {(tc, "0" if side[tc] == thin else str(stride)) for tc in side}
    tail = asm[asm.index("HalfPLR: re-enable TDM"):asm.index("label_Skip_HPLR_Adjust:")]
    assert len(re.findall(r"v_xor_b32 v\[vgprLocalReadAddr\w+(?:-\d+)?\], v\[vgprLocalReadSwapAddr", tail)) == 4


_HALFPLR_MASK = re.compile(r"^\s*s_cmov_b32 s\[sgpr([\w+]+)\], 0\b")
_HALFPLR_MASKED = re.compile(r"^\s*(?:tensor_load_to_lds s\[sgpr(tdm\w+Group0):"
                             r"|s_cselect_b32 \S+, \S+, s\[sgpr(tdm\w+Incs)\])")
_SGPR_SET = re.compile(r"^\.set sgpr(\w+), (\S+)", re.M)


def _sgprRegister(asm):
    """Resolve an SGPR name such as tdmMXSAGroup0+0 to one register through the kernel's .set aliases.

    A scale riding another tensor's descriptor set has its group0 aliased to the set's, so a mask written through
    either name disables the set's loads.
    """
    table = {}
    for name, value in _SGPR_SET.findall(asm):
        if value != "UNDEF":
            table.setdefault(name, value)

    def register(reg):
        name, _, off = reg.partition("+")
        off, seen = int(off or 0), set()
        while name in table and name not in seen:
            seen.add(name)
            value = table[name]
            if value.isdigit():
                return int(value) + off
            alias = re.fullmatch(r"sgpr(\w+)\+(\d+)", value)
            if alias is None:
                break
            name, off = alias.group(1), off + int(alias.group(2))
        return "%s+%d" % (name, off)
    return register


def _halfPlrUnmasked(asm):
    """Main-loop TDM loads and increment selects not masked by the loop-counter test since the last use."""
    register = _sgprRegister(asm)
    lines = asm.splitlines()
    begin = lines.index("label_LoopBeginL:")
    end = next(i for i in range(begin, len(lines)) if re.search(r"s_cbranch_scc[01] label_LoopBeginL\b", lines[i]))
    masked, unmasked, compare = set(), [], ""
    for line in lines[begin:end]:
        if re.match(r"\s*s_(?:bit)?cmp", line):
            compare = line
        mask = _HALFPLR_MASK.match(line)
        if mask and "sgprLoopCounterL" in compare:
            masked.add(register(mask.group(1)))
            continue
        use = _HALFPLR_MASKED.match(line)
        if use:
            reg = register(use.group(1) + "+0" if use.group(1) else use.group(2))
            if reg not in masked:
                unmasked.append(line.strip())
            masked.discard(reg)
    return unmasked


def _withoutLoopMasks(asm):
    """asm with every HalfPLR mask after label_LoopBeginL dropped, the positive control of _halfPlrUnmasked."""
    lines = asm.splitlines()
    begin = lines.index("label_LoopBeginL:")
    return "\n".join("s_nop 0" if i > begin and _HALFPLR_MASK.match(line) else line for i, line in enumerate(lines))


@pytest.mark.parametrize("pgrA, pgrB, halfPLR", [(1, 2, 1), (1, 2, 3), (2, 1, 2), (2, 1, 3)])
def test_thin_first_refills_a_halved_single_buffered_tensor_at_the_end_of_the_trip(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, halfPLR):
    thin, thick = ("A", "B") if pgrA < pgrB else ("B", "A")
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, HalfPLR=halfPLR,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True and DP.dcpThinFirst(sol), out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-2000:])
    assert _halfPlrUnmasked(asm) == []
    # Both refills sit after the write-descriptor swap, the single-buffered one first.
    loop = asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]
    fills = [m.group(1) for m in re.finditer(r"^tensor_load_to_lds s\[sgprtdm(A|B)Group0:", loop, re.M)]
    assert fills[:2] == [thin, thick], fills


@pytest.mark.parametrize("pgrA, pgrB, clusterDim", [(1, 2, [2, 1]), (2, 1, [1, 2]), (1, 2, [2, 4])])
def test_thin_first_with_halfplr_stays_rejected_under_a_cluster(_gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA,
                                                                pgrB, clusterDim):
    halfPLR = 2 if pgrA < pgrB else 1
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, HalfPLR=halfPLR, ClusterDim=clusterDim,
                       InitCIterWmma=1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is not True
    assert "needs ClusterDim [1, 1] with HalfPLR=%d" % halfPLR in out, out

@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_halfplr_masks_every_last_trip_fill_of_a_divergent_tdmfuse1_pair(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB):
    # HalfPLR halves the double-buffered tensor: B (2) when A is single-buffered, A (1) otherwise.
    halfPLR = 2 if pgrA < pgrB else 1
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, HalfPLR=halfPLR,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True and DP.dcpThinFirst(sol), out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-2000:])
    loop = asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]
    loads = re.findall(r"tensor_load_to_lds s\[sgpr(tdm\w+Group0):", loop)
    assert sorted(set(loads)) == ["tdmAGroup0", "tdmBGroup0"], loads
    assert _halfPlrUnmasked(asm) == []
    assert _halfPlrUnmasked(asm.replace("s_cmov_b32 s[sgprtdmBGroup0+0], 0", "s_nop 0"))



@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("pgrA, pgrB, mi, depthU", _SEGMENT_INTERLEAVE_PAIRS)
def test_thin_first_runs_with_the_divergent_segment_interleave(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, depthU, clustered):
    thin = "A" if pgrA < pgrB else "B"
    clusterDim = ([2, 1] if thin == "A" else [1, 2]) if clustered else [1, 1]
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=mi, DepthU=depthU, LDSTrInst=False,
                       ClusterDim=clusterDim, LDSSegmentInterleave=1, InitCIterWmma=0 if clustered else -1,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True and sol["LDSSegmentInterleave"] == 1 and DP.dcpThinFirst(sol), out
    stride = sol["LDSSegInterleaveOffsets"]["dcpThickStride"]
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-2000:])
    # The interleaved single-buffered tensor is still one transfer per wave and trip, beside the double-buffered one.
    loop = asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]
    assert sorted(re.findall(r"^tensor_load_to_lds s\[sgpr(tdm\w+Group0):", loop, re.M)) == ["tdmAGroup0", "tdmBGroup0"]
    # The double-buffered descriptor swaps between its blocks by the interleaved stride, in the prologue and the loop.
    swaps = re.findall(r"^s_mov_b32 s\d+, -(\d+)\s+// Init as -blk", asm, re.M)
    assert swaps and set(swaps) == {str(stride)}, (swaps, stride)

def test_divergent_segment_interleave_names_why_it_cannot_apply(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, LDSTrInst=False, LDSSegmentInterleave=1)
    assert sol.get("Valid") is not True and "interleaves both tensors" in out, out


def test_solution_equal_one_degenerates_to_scalar(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, PrefetchGlobalRead=1,
                       PrefetchGlobalReadA=1, PrefetchGlobalReadB=1)
    assert sol.get("Valid") is True, out
    assert sol.get("PrefetchGlobalRead") == 1
    assert sol.get("PrefetchGlobalReadA") is None
    assert sol.get("PrefetchGlobalReadB") is None
    assert "equal pair" in out
    assert "may overwrite LDS data still being read" in out


def test_solution_auto_equal_pair_degenerates_to_scalar(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys,
                       PrefetchGlobalRead=2, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1)
    assert sol.get("Valid") is True, out
    assert sol.get("PrefetchGlobalRead") == 2
    assert sol.get("PrefetchGlobalReadA") is None
    assert sol.get("PrefetchGlobalReadB") is None


def test_solution_degenerate_zero_falls_back_to_scalar(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys,
                       PrefetchGlobalRead=2, PrefetchGlobalReadA=0, PrefetchGlobalReadB=0)
    assert sol.get("Valid") is True, out
    assert sol.get("PrefetchGlobalRead") == 0
    assert sol.get("PrefetchGlobalReadA") is None
    assert sol.get("PrefetchGlobalReadB") is None
    assert "equal pair" in out


# ---------------------------------------------------------------------------
# Scalar vs PGRA/PGRB through assignDerivedParameters.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pgrA, pgrB, expected", [(-1, 1, (2, 1)), (1, -1, (1, 2))])
def test_solution_one_sided_auto_searches_the_constrained_pair(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, expected):
    sol, out = _derive(gfx1250_iim, assembler, capsys,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    assert (sol.get("PrefetchGlobalReadA"), sol.get("PrefetchGlobalReadB")) == expected


@pytest.mark.parametrize("pgrA, pgrB", [(-1, 2), (2, -1)])
def test_solution_one_sided_auto_can_pick_the_equal_pair_and_degenerate(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    assert sol.get("PrefetchGlobalRead") == 2
    assert sol.get("PrefetchGlobalReadA") is None
    assert sol.get("PrefetchGlobalReadB") is None


def test_solution_both_auto_picks_max_lds_pair(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys,
                       PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1)
    assert sol.get("Valid") is True, out
    assert sol.get("PrefetchGlobalRead") == 2
    assert (sol.get("PrefetchGlobalReadA"), sol.get("PrefetchGlobalReadB")) == (None, None)


@pytest.mark.parametrize("pgrA, pgrB, expected", [(1, 2, (1, 2)), (2, 1, (2, 1))])
def test_solution_per_tensor_values_win_over_the_legacy_scalar(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, expected):
    sol, out = _derive(gfx1250_iim, assembler, capsys, PrefetchGlobalRead=2,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    assert (sol.get("PrefetchGlobalReadA"), sol.get("PrefetchGlobalReadB")) == expected
    assert decouplePGRBlocks(sol) == (True, expected[0], expected[1])


DCP_THICK_WAIT_UNCOVERED = 11


def _thickWaitKernel(pgrA=1, pgrB=2, **overrides):
    ks = {
        "PrefetchGlobalRead": max(pgrA, pgrB),
        "PrefetchGlobalReadA": pgrA,
        "PrefetchGlobalReadB": pgrB,
        "TDMFuse": 0,
        "InitCIterWmma": 0,
        # Keys so TDMFuse=1 actually resolves to paired, not the default grouping.
        "TDMInst": 3,
        "TDMSplit": False,
        "UseSubtileImpl": False,
        "NumWaves": 4,
        "enableTDMA": True,
        "enableTDMB": True,
        "ProblemType": {"MXBlockA": 32, "MXBlockB": 32},
    }
    ks.update(overrides)
    return ks


# ---------------------------------------------------------------------------
# The thin-first schedule: the thin side issues first; the sides are still named by blocks.
# ---------------------------------------------------------------------------
def _thinFirstKernel(pgrA=1, pgrB=2, **overrides):
    ks = _thickWaitKernel(pgrA, pgrB, TDMFuse=1, ScheduleIterAlg=4, HalfPLR=0,
                          PrefetchLocalRead=1, InnerUnroll=1, TDMPlusLdsBuf=0, ExpandPointerSwap=False,
                          GlobalSplitU=1, StaggerU=0, ClusterDim=[1, 1])
    ks.update(overrides)
    return ks


@pytest.mark.parametrize("pgrA, pgrB, first, thick", [(1, 2, ("A", "B"), "B"), (2, 1, ("B", "A"), "A")])
def test_thin_first_issues_the_single_buffered_tensor_first(pgrA, pgrB, first, thick):
    ks = _thinFirstKernel(pgrA, pgrB)
    assert DP.dcpThinFirst(ks)
    assert tdmWaveIssueOrder(ks, "A", "B") == first
    assert DP.dcpThickTensor(ks) == thick, "the double-buffered side must not follow the issue order"


@pytest.mark.parametrize("pgrA, pgrB", [(2, 2), (1, 1)])
def test_thin_first_leaves_a_pair_without_a_thin_side_alone(pgrA, pgrB):
    ks = _thinFirstKernel(pgrA, pgrB)
    assert not DP.dcpThinFirst(ks)
    assert tdmWaveIssueOrder(ks, "A", "B") == ("A", "B")
    assert DP.dcpThickTensor(ks) is None
    assert "one LDS block" in DP.dcpThinFirstUnsupportedReason(ks)


@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_accepts_the_paired_scope(pgrA, pgrB):
    assert DP.dcpThinFirstUnsupportedReason(_thinFirstKernel(pgrA, pgrB)) is None


@pytest.mark.parametrize("overrides, needle", [
    ({"TDMFuse": 0}, "TDMFuse=1"),
    ({"NumWaves": 1}, "TDMFuse=1"),
    ({"TDMSplit": True}, "TDMSplit=0"),
    ({"TDMSplitA": 1}, "TDMSplit=0"),
    ({"TDMSplitB": 2}, "TDMSplit=0"),
    ({"HalfPLR": 1, "ClusterDim": [2, 1], "ClusterBarrier": True}, "HalfPLR=1"),
    ({"PrefetchLocalRead": 0}, "PrefetchLocalRead >= 1"),
    ({"PrefetchLocalRead": 2, "DepthU": 256, "MatrixInstK": 128}, "below the 2 sub-iterations of a trip"),
    ({"PrefetchLocalRead": 1, "InnerUnroll": 2, "DepthU": 256, "MatrixInstK": 128}, "below the 1 sub-iterations"),
    ({"ExpandPointerSwap": True}, "ExpandPointerSwap=0"),
    ({"ClusterDim": [2, 1]}, "ClusterBarrier"),
])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_rejects_what_it_does_not_support(pgrA, pgrB, overrides, needle):
    reason = DP.dcpThinFirstUnsupportedReason(_thinFirstKernel(pgrA, pgrB, **overrides))
    assert reason is not None and needle in reason, reason


@pytest.mark.parametrize("tdmPlusLdsBuf", [1, -1])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_divergent_pair_falls_back_from_tdmplusldsbuf_to_two_blocks(_gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                     pgrA, pgrB, tdmPlusLdsBuf):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, TDMPlusLdsBuf=tdmPlusLdsBuf,
                       PrefetchGlobalRead=2, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True and DP.dcpThinFirst(sol), out
    assert sol["TDMPlusLdsBuf"] == 0
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs


def test_solution_keeps_an_equal_pair_off_the_thin_first_schedule(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, PrefetchGlobalReadA=2, PrefetchGlobalReadB=2)
    assert sol.get("Valid") is True, out
    assert not DP.dcpThinFirst(sol) and "DCPThinFirst" not in sol


_F8F4 = {
    "MacDataTypeA": DataType("F8"),
    "MacDataTypeB": DataType("F4"),
    "MXBlockA": 32,
    "MXBlockB": 32,
}


def _postConversionState(**overrides):
    """Tuning-path state: four-item MatrixInstruction; MacroTile0/1 not yet assigned."""
    state = {
        "PrefetchGlobalRead": 2,
        "DepthU": 256,
        "MaxLDS": 327680,
        "WavefrontSize": 32,
        "MatrixInstruction": [16, 16, 128, 1],
        "MIBlock": [16, 16, 128, 1, 1, 1],
        "MIWaveTile": [2, 8],
        "MIWaveGroup": [2, 2],
        "SourceSwap": False,
        "ProblemType": _F8F4,
    }
    state.update(overrides)
    return state


# ---------------------------------------------------------------------------
# Auto LDS search on the four-item MatrixInstruction tuning path.
# ---------------------------------------------------------------------------
def test_four_item_matrix_instruction_still_yields_a_tile():
    assert _macroTileFromState(_postConversionState()) == (64, 256)


def test_auto_selection_evaluates_every_candidate_on_the_normal_path(monkeypatch):
    import tensilelite.Components.DecouplePGR as dcp

    seen = []
    real = dcp.decouplePGRLdsBytesEstimate

    def spy(ks, problemType=None):
        seen.append((ks.get("PrefetchGlobalReadA"), ks.get("PrefetchGlobalReadB")))
        return real(ks, problemType)

    monkeypatch.setattr(dcp, "decouplePGRLdsBytesEstimate", spy)
    selected = pgrAutoPairSelectMaxLds(2, _postConversionState(), _F8F4)
    assert seen == [(2, 2), (2, 1), (1, 2)]
    assert selected == (2, 2)


def test_auto_selection_rejects_when_no_candidate_fits_in_lds():
    assert pgrAutoPairSelectMaxLds(2, _postConversionState(MaxLDS=1024), _F8F4) is None


def test_auto_selection_steps_down_to_a_divergent_pair_when_the_equal_pair_will_not_fit():
    state = _postConversionState()
    probe = dict(state, MacroTile0=64, MacroTile1=256)
    probe["PrefetchGlobalReadA"], probe["PrefetchGlobalReadB"] = 2, 2
    # Packed size at MaxLDS=0: a cap just below it must not still admit (2, 2).
    equalPairLds = decouplePGRLdsBytesEstimate(dict(probe, MaxLDS=0), _F8F4)
    selected = pgrAutoPairSelectMaxLds(2, _postConversionState(MaxLDS=equalPairLds - 1), _F8F4)
    assert selected is not None and selected[0] != selected[1]
    assert ldsBlocksForPgrLevel(selected[0]) != ldsBlocksForPgrLevel(selected[1])


def test_auto_selection_rejects_when_the_tile_cannot_be_derived():
    state = _postConversionState()
    for key in ("MIBlock", "MIWaveTile", "MIWaveGroup", "MatrixInstruction"):
        state.pop(key, None)
    assert pgrAutoPairSelectMaxLds(2, state, _F8F4) is None


@pytest.mark.parametrize("depthU", [None, 0, -1])
def test_auto_selection_rejects_an_unresolved_depthu(depthU):
    state = _postConversionState()
    if depthU is None:
        state.pop("DepthU")
    else:
        state["DepthU"] = depthU
    assert pgrAutoPairSelectMaxLds(2, state, _F8F4) is None


@pytest.mark.parametrize("mi, shortcut, derived", [
    ([32, 32, 1, 2, 1, 4, 1, 2, 2], (256, 64), (256, 128)),
    ([16, 16, 32, 4, 1, 2, 2, 2, 2], (64, 64), (64, 256)),
    ([16, 16, 64, 2, 1, 4, 2, 2, 2], (128, 64), (128, 128)),
])
def test_matrix_inst_b_is_distributed_into_the_block_before_the_wave_group(mi, shortcut, derived):
    assert shortcut != derived, "fixture must describe a case the shortcut got wrong"
    assert macroTileFromMatrixInstruction(mi, 32) == derived


def test_state_geometry_beats_a_stale_nine_item_matrix_instruction():
    state = _postConversionState(
        MatrixInstruction=[32, 32, 1, 2, 1, 4, 1, 2, 2],
        MIBlock=[32, 32, 1, 2, 2, 1], MIWaveTile=[4, 1], MIWaveGroup=[1, 4])
    assert _macroTileFromState(state) == (256, 128)


# ---------------------------------------------------------------------------
# Level 0 in a divergent pair.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pgrA, pgrB", [(0, 2), (2, 0), (0, 3), (3, 0)])
def test_divergent_level_zero_is_rejected(pgrA, pgrB):
    ks = {"PrefetchGlobalRead": min(max(pgrA, pgrB), 1),
          "PrefetchGlobalReadA": pgrA, "PrefetchGlobalReadB": pgrB,
          "_ScheduleIterAlg": 0, "PrefetchLocalRead": 1, "DepthU": 256,
          "LocalSplitU": 1, "InnerUnroll": 1, "MatrixInstK": 128, "NumWaves": 4,
          "EnableMatrixInstruction": True}
    reason = divergentPairUnsupportedReason(ks)
    assert reason is not None
    assert "level 0" in reason


@pytest.mark.parametrize("pgrA, pgrB, heldTc", [(-1, 0, "B"), (0, -1, "A")])
def test_one_sided_auto_against_a_pinned_zero_names_the_real_reason(pgrA, pgrB, heldTc):
    state = _postConversionState(PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    reason = resolvePrefetchGlobalReadSpecialValues(state)
    assert reason is not None
    assert "PrefetchGlobalRead%s=0" % heldTc in reason
    assert "level 0" in reason
    assert "no LDS-feasible pair" not in reason


# ---------------------------------------------------------------------------
# Legality is a ranking filter, not a post-hoc rejection.
# ---------------------------------------------------------------------------
def test_candidates_above_two_blocks_never_enter_the_ranking():
    # Import here so a missing symbol fails this test, not collection.
    from tensilelite.Components.DecouplePGR import autoPairCandidateIsLegal

    legal = [p for p in pgrAutoPairCandidates(4) if autoPairCandidateIsLegal(*p)]
    assert (3, 2) not in legal and (2, 3) not in legal and (4, 3) not in legal
    assert (2, 2) in legal and (2, 1) in legal and (1, 2) in legal
    assert (3, 3) in legal and (4, 4) in legal, "equal pairs degenerate to scalar"


def test_no_candidate_can_strand_a_legal_pair():
    for pgrA, pgrB in pgrAutoPairCandidates(5):
        blocks = (ldsBlocksForPgrLevel(pgrA), ldsBlocksForPgrLevel(pgrB))
        assert blocks[0] == blocks[1] or max(blocks) <= 2, (pgrA, pgrB)

    state = _postConversionState(PrefetchGlobalRead=3)
    probe = dict(state, MacroTile0=64, MacroTile1=256)

    def estimate(pair):
        probe["PrefetchGlobalReadA"], probe["PrefetchGlobalReadB"] = pair
        return decouplePGRLdsBytesEstimate(probe, _F8F4)

    # Cap that admits (2, 2) but not (3, 3).
    cap = estimate((2, 2))
    assert cap < estimate((3, 3)), "fixture must reproduce the stranding band"
    selected = pgrAutoPairSelectMaxLds(3, _postConversionState(PrefetchGlobalRead=3, MaxLDS=cap), _F8F4)
    assert selected == (2, 2)


# ---------------------------------------------------------------------------
# Fixture vs matrixInstructionToMIParameters.
# ---------------------------------------------------------------------------
def test_fixture_matches_the_real_conversion():
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    iim = shared_isa_info_map_or_skip("gfx1250")
    isa = gfxToIsa("gfx1250")
    problemType = {"DataType": DataType("F8"), "MXBlockA": 32, "MXBlockB": 32}
    produced = matrixInstructionToMIParameters(
        [16, 16, 128, 1, 1, 2, 8, 2, 2], isa, 32, problemType, [32, 4, 1], iim)
    fixture = _postConversionState()
    assert produced["MatrixInstruction"] == fixture["MatrixInstruction"]
    assert list(produced["MIBlock"]) == fixture["MIBlock"]
    assert list(produced["MIWaveTile"]) == fixture["MIWaveTile"]
    assert list(produced["MIWaveGroup"]) == fixture["MIWaveGroup"]


# ---------------------------------------------------------------------------
# Estimate vs setLdsOffsets / setLdsOffsetsDecoupled.
# ---------------------------------------------------------------------------
def _estimateProbe(**overrides):
    probe = _postConversionState(MacroTile0=64, MacroTile1=256)
    probe.update(overrides)
    return probe


def test_equal_pair_block_is_rounded_to_a_power_of_two_only_while_it_fits():
    rounded = decouplePGRLdsBytesEstimate(
        _estimateProbe(MaxLDS=1 << 30, PrefetchGlobalReadA=2, PrefetchGlobalReadB=2),
        _F8F4)
    packed = decouplePGRLdsBytesEstimate(
        _estimateProbe(MaxLDS=rounded - 1, PrefetchGlobalReadA=2, PrefetchGlobalReadB=2),
        _F8F4)
    assert rounded > packed, "fixture must reach the round-up, or it tests nothing"
    block = packed // 2
    assert packed == 2 * block
    swapStride = rounded - block
    assert swapStride & (swapStride - 1) == 0, "the swap stride has to be a power of two"
    assert block <= swapStride < 2 * block, "and the smallest one that holds the block"


def test_the_round_up_can_never_cost_a_pair_that_fitted():
    for maxLds in range(49152, 327681, 4096):
        probe = _estimateProbe(MaxLDS=maxLds, PrefetchGlobalReadA=2, PrefetchGlobalReadB=2)
        est = decouplePGRLdsBytesEstimate(probe, _F8F4)
        packed = decouplePGRLdsBytesEstimate(dict(probe, MaxLDS=0), _F8F4)
        assert est == packed or est <= maxLds, maxLds


def test_divergent_pair_is_packed_with_no_stride_round_up():
    probe = _estimateProbe(PrefetchGlobalReadA=2, PrefetchGlobalReadB=1)
    ldsA, ldsMXSA, ldsMXSB, ldsB = (
        _ldsAlignedBytes(probe, _F8F4, mxTc, probe["DepthU"],
                         probe["MacroTile0"] if "A" in mxTc else probe["MacroTile1"])
        for mxTc in ("A", "MXSA", "MXSB", "B"))
    assert (decouplePGRLdsBytesEstimate(probe, _F8F4)
            == 2 * (ldsA + ldsMXSA) + (ldsMXSB + ldsB))
    probe["PrefetchGlobalReadA"], probe["PrefetchGlobalReadB"] = 1, 2
    assert (decouplePGRLdsBytesEstimate(probe, _F8F4)
            == (ldsA + ldsMXSA) + 2 * (ldsMXSB + ldsB))


_RESOLVED_LDS_KEYS = (
    "DepthU", "MacroTile0", "MacroTile1", "MaxLDS", "ConvertAfterDS",
    "LdsPadA", "LdsPadB", "LdsPadMXSA", "LdsPadMXSB",
    "LdsBlockSizePerPadA", "LdsBlockSizePerPadB",
    "LdsBlockSizePerPadMXSA", "LdsBlockSizePerPadMXSB",
    "UnrollMajorLDSA", "UnrollMajorLDSB", "UnrollMajorLDSMXSA", "UnrollMajorLDSMXSB",
    "DirectToVgprA", "DirectToVgprB", "DirectToVgprMXSA", "DirectToVgprMXSB",
)


# At TDMFuse 2 MXSB rides A's descriptor set, at 3 MXSA rides B's.
_RIDERS = {2: ("MXSB", "A"), 3: ("MXSA", "B")}


def _thinSet(thin, tdmFuse):
    """Tensors on the single-buffered blocks: a riding scale moves with its set owner."""
    rider, owner = _RIDERS.get(tdmFuse, (None, None))
    members = {thin, "MXS" + thin} - {rider} | ({rider} if owner == thin else set())
    return tuple(tc for tc in ("A", "MXSA", "B", "MXSB") if tc in members)


@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
@pytest.mark.parametrize("tdmFuse", [2, 3])
def test_divergent_shared_scale_set_takes_its_owners_blocks(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    rider, owner = _RIDERS[tdmFuse]
    assert DP.dcpLdsSide(rider) != owner == DP.dcpLdsSide(rider, sol)
    assert DP.dcpThinSet(sol) == _thinSet("A" if pgrA < pgrB else "B", tdmFuse)
    blocks = {"A": (pgrA, sol["LdsOffsetBlkA"], 0),
              "B": (pgrB, sol["LdsOffsetBlkB"], pgrA * sol["LdsOffsetBlkA"])}
    # One compare against the owner's second copy swaps the set, so every member sits
    # in the owner's block, after the owner.
    assert sol["LdsOffset%s" % owner] == blocks[owner][2]
    for tc in ("A", "MXSA", "MXSB", "B"):
        nBlk, stride, base = blocks[DP.dcpLdsSide(tc, sol)]
        offset = sol["LdsOffset%s" % tc]
        assert base <= offset and offset + sol["LdsNumElementsAligned%s" % tc] <= base + stride, tc
        if tc != "A":
            assert sol.get("LdsOffset%s_Blk" % tc) == (offset + stride if nBlk > 1 else None), tc
    # LdsNumBytes ends where the last copy of the last member ends; B counts its unaligned size.
    assert sol["LdsNumBytes"] == max(
        sol["LdsOffset%s" % tc] + (blocks[DP.dcpLdsSide(tc, sol)][0] - 1) * blocks[DP.dcpLdsSide(tc, sol)][1]
        + (sol["ldsNumBytesB"] if tc == "B" else sol["LdsNumElementsAligned%s" % tc])
        for tc in ("A", "MXSA", "MXSB", "B")), sol["LdsNumBytes"]
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-2000:])


def _derivedLdsBytesAB(sol, pgrA, pgrB):
    """ldsNumBytesAB as the derivation computed it, read back off its offsets."""
    nBlkA, nBlkB = ldsBlocksForPgrLevel(pgrA), ldsBlocksForPgrLevel(pgrB)
    ldsB = sol.get("ldsNumBytesB")
    if nBlkA != nBlkB:
        lastB = (sol.get("LdsOffsetMXSB") + (nBlkB - 1) * sol.get("LdsOffsetBlkB")
                 + sol.get("LdsNumElementsAlignedMXSB") + ldsB)
        return max(lastB, nBlkA * sol.get("LdsOffsetBlkA"))
    return ((max(sol.get("NumLdsBlk"), 2) - 1) * sol.get("LdsOffsetA_Blk")
            + sol.get("LdsOffsetB") + ldsB)


@pytest.mark.parametrize("pgrA, pgrB", [(2, 2), (2, 1), (1, 2)])
def test_estimate_matches_the_derivation_once_the_padding_is_resolved(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys,
                       PrefetchGlobalRead=max(pgrA, pgrB),
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    probe = {key: sol.get(key) for key in _RESOLVED_LDS_KEYS}
    probe["ProblemType"] = sol.get("ProblemType")
    probe["PrefetchGlobalRead"] = max(pgrA, pgrB)
    probe["PrefetchGlobalReadA"], probe["PrefetchGlobalReadB"] = pgrA, pgrB
    assert (decouplePGRLdsBytesEstimate(probe, sol.get("ProblemType"))
            == _derivedLdsBytesAB(sol, pgrA, pgrB))


@pytest.mark.parametrize("tdmFuse, pgrA, pgrB", [(2, 1, 2), (2, 2, 1), (3, 1, 2), (3, 2, 1), (1, 2, 1)])
def test_estimate_puts_the_riding_scale_in_its_set_owners_blocks(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    # TDMFuse=1 seats each scale on its own data tensor's set: nothing rides, nothing moves.
    assert DP.dcpRidingScale(sol) == _RIDERS.get(tdmFuse, (None,))[0]
    # Auto's ranking runs before NumWaves is derived. With the padding resolved it keeps the pair at
    # MaxLDS = LdsNumBytes and drops it one byte lower: it lays the riding scale out as the derivation does.
    keys = _RESOLVED_LDS_KEYS + ("PrefetchGlobalRead", "ProblemType", "TDMInst", "TDMFuse", "WavefrontSize",
                                 "MatrixInstruction", "MIBlock", "MIWaveTile", "MIWaveGroup", "SourceSwap")
    state = {key: sol.get(key) for key in keys}
    for maxLds, kept in ((sol["LdsNumBytes"], [(pgrA, pgrB)]), (sol["LdsNumBytes"] - 1, [])):
        assert pgrAutoPairRanking(2, dict(state, MaxLDS=maxLds), sol.get("ProblemType"),
                                  fixedA=pgrA, fixedB=pgrB) == kept
    assert decouplePGRLdsBytesEstimate(sol, sol.get("ProblemType")) == sol["LdsNumBytes"]


# ---------------------------------------------------------------------------
# (2, 1) vs (1, 2): same LDS, different thick tensor / local-read order.
# ---------------------------------------------------------------------------
_F8F8 = {
    "MacDataTypeA": DataType("F8"),
    "MacDataTypeB": DataType("F8"),
    "MXBlockA": 32,
    "MXBlockB": 32,
}


def _tiedPairState(miWaveTile, miWaveGroup, **overrides):
    """A state where (2, 1) and (1, 2) cost the same LDS."""
    state = {
        "PrefetchGlobalRead": 2,
        "DepthU": 256,
        "MaxLDS": 327680,
        "WavefrontSize": 32,
        "MatrixInstruction": [16, 16, 128, 1],
        "MIBlock": [16, 16, 128, 1, 1, 1],
        "MIWaveTile": list(miWaveTile),
        "MIWaveGroup": list(miWaveGroup),
        "MIInputPerThreadA": 64,
        "MIInputPerThreadB": 64,
        "SourceSwap": False,
        "ProblemType": _F8F8,
    }
    state.update(overrides)
    return state


def _tiedPairCap(state):
    """The MaxLDS that admits the two divergent pairs and nothing deeper."""
    probe = dict(state, MacroTile0=128, MacroTile1=128,
                 PrefetchGlobalReadA=2, PrefetchGlobalReadB=1)
    tied = decouplePGRLdsBytesEstimate(probe, _F8F8)
    probe["PrefetchGlobalReadA"], probe["PrefetchGlobalReadB"] = 1, 2
    assert decouplePGRLdsBytesEstimate(probe, _F8F8) == tied, \
        "expected equal LDS for (2, 1) and (1, 2)"
    probe["PrefetchGlobalReadA"], probe["PrefetchGlobalReadB"] = 2, 2
    assert decouplePGRLdsBytesEstimate(probe, _F8F8) > tied, \
        "and the equal pair has to be what this cap excludes"
    return tied


_TIED_SHAPES = [
    # A reads four times what B does at the same tile, so A takes the second block
    ([8, 2], [1, 4], (2, 1)),
    ([2, 8], [4, 1], (1, 2)),
    # Neither side reads more: the pinned arm
    ([4, 4], [2, 2], (2, 1)),
]


def test_equal_macro_tile_does_not_mean_equal_mi_wave_tile():
    tiles = {tuple(_macroTileFromState(_tiedPairState(wt, wg)))
             for wt, wg, _ in _TIED_SHAPES}
    assert tiles == {(128, 128)}
    assert len({tuple(wt) for wt, _, _ in _TIED_SHAPES}) == len(_TIED_SHAPES)


@pytest.mark.parametrize("miWaveTile, miWaveGroup, expected", _TIED_SHAPES)
def test_auto_makes_the_heavier_local_read_side_thick(miWaveTile, miWaveGroup, expected):
    state = _tiedPairState(miWaveTile, miWaveGroup)
    state["MaxLDS"] = _tiedPairCap(state)
    assert pgrAutoPairSelectMaxLds(2, state, _F8F8) == expected


@pytest.mark.parametrize("miWaveTile, miWaveGroup, expected", _TIED_SHAPES)
def test_auto_tie_break_does_not_depend_on_the_candidate_order(
        monkeypatch, miWaveTile, miWaveGroup, expected):
    state = _tiedPairState(miWaveTile, miWaveGroup)
    state["MaxLDS"] = _tiedPairCap(state)
    ordered = DP.pgrAutoPairCandidates
    monkeypatch.setattr(DP, "pgrAutoPairCandidates",
                        lambda pgr: list(reversed(ordered(pgr))))
    assert pgrAutoPairSelectMaxLds(2, state, _F8F8) == expected


def test_auto_weighs_the_wave_tile_by_its_own_input_count():
    state = _tiedPairState([4, 4], [2, 2], MIInputPerThreadA=32)
    state["MaxLDS"] = _tiedPairCap(state)
    assert pgrAutoPairSelectMaxLds(2, state, _F8F8) == (1, 2)


def ks(fuse=0, pgrA=2, pgrB=1, **over):
    """A solution state that satisfies every guard the grouping consults."""
    state = {
        "PrefetchGlobalRead": 1,
        "PrefetchGlobalReadA": pgrA,
        "PrefetchGlobalReadB": pgrB,
        "TDMFuse": fuse,
        "TDMInst": 3,
        "TDMSplit": False,
        "UseSubtileImpl": False,
        "NumWaves": 4,
        "enableTDMA": True,
        "enableTDMB": True,
        "ProblemType": {"MXBlockA": 32, "MXBlockB": 32},
    }
    if pgrA is None:
        del state["PrefetchGlobalReadA"]
    if pgrB is None:
        del state["PrefetchGlobalReadB"]
    state.update(over)
    return state


# Every pair shape derivation can hand the writer. None/None is the legacy
# scalar shape, which is also what an equal (k, k) pair is folded to by
# equalPairDegeneratesToScalar before it reaches the writer.
PAIRS = (
    (None, None, "scalar"),
    (0, 0, "equal"),
    (1, 1, "equal"),
    (2, 2, "equal"),
    (1, 0, "equal"),
    (2, 1, "divergent"),
    (1, 2, "divergent"),
    (2, 0, "divergent"),
    (0, 2, "divergent"),
)


# Expected A/B separation per row, written out so it cannot share a bug with the table.
ROW_SEPARATES_AB = {
    "MX_AB": False,     # {A,B} + {MXSA,MXSB}
    "paired": True,     # {A,MXSA} + {MXSB,B}
    "A_MX": True,       # {A,MXSA,MXSB} + {B}
    "B_MX": True,       # {B,MXSA,MXSB} + {A}
    "AB_first": False,  # {A,B} + {A} + {B} + {MXSA,MXSB}: region 0 still seats both
    "unfused": True,    # {A} + {B}
}


# What a row needs before it is accepted, on top of what `ks()` already gives.
ROW_PRECONDITIONS = {
    "AB_first": {"UseLoopModel": True, "TDMSplitA": 1, "TDMSplitB": 1},
}

def test_every_grouping_row_has_a_stated_expectation():
    assert set(ROW_SEPARATES_AB) == set(TDM_GROUPS), (
        "a grouping row was added without stating whether it separates A from B")


@pytest.mark.parametrize("name", sorted(TDM_GROUPS))
def test_separate_ab_descriptors_over_every_grouping_row(name, monkeypatch):
    monkeypatch.setattr(TF, "tdmGrouping", lambda _s: TDM_GROUPS[name])
    assert tdmSeparateABDescriptors(ks()) is ROW_SEPARATES_AB[name]


@pytest.mark.parametrize("pgrA,pgrB,shape", PAIRS)
def test_presence_follows_the_pair_not_the_fuse_integer(pgrA, pgrB, shape):
    present = {
        fuse: decoupledThickGateRelaxation(ks(fuse=fuse, pgrA=pgrA, pgrB=pgrB)) is not None
        for fuse in sorted(TDM_FUSE_GROUPING)
    }
    # The thin-first gate comes from the LDS tokens, so it needs A and B on separate descriptor sets.
    assert present == {fuse: shape == "divergent" and ROW_SEPARATES_AB[row]
                       for fuse, row in TDM_FUSE_GROUPING.items()}


@pytest.mark.parametrize("fuse,expected", sorted(TDM_FUSE_GROUPING.items()))
def test_reachable_fuse_integers_resolve_to_their_row(fuse, expected):
    assert tdmGrouping(ks(fuse=fuse, **ROW_PRECONDITIONS.get(expected, {}))).name == expected


# Declined TDMFuse must not look paired. Unreachable in Valid solutions.
DECLINES = (
    ("UseSubtileImpl", {"UseSubtileImpl": True}),
    ("NumWaves==1", {"NumWaves": 1}),
    ("TDM moves A only", {"TDMInst": 1}),
    ("TDM moves B only", {"TDMInst": 2}),
)


# Not declines: the split is per operand, and ONE live scale still has a data tensor's set to
# ride, so it keeps `paired`. Only a problem with no scale at all has nothing to pair.
RESOLVES = (
    ("TDMSplit", {"TDMSplit": True}, "paired"),
    ("no MX scale on A", {"ProblemType": {"MXBlockA": 0, "MXBlockB": 32}}, "paired"),
    ("no MX scale on B", {"ProblemType": {"MXBlockA": 32, "MXBlockB": 0}}, "paired"),
    # The scale-less row carries paired's name too; only the row object separates them.
    ("no MX scale at all", {"ProblemType": {"MXBlockA": 0, "MXBlockB": 0}}, "paired"),
)


@pytest.mark.parametrize("why,override,expected", RESOLVES)
def test_a_relaxed_precondition_resolves_to_its_own_row(why, override, expected):
    assert tdmGrouping(ks(fuse=1, **override)).name == expected, why


@pytest.mark.parametrize("why,override", DECLINES)
def test_declined_fusion_falls_back_to_the_shared_grouping(why, override):
    assert tdmGrouping(ks(fuse=1, **override)).name == TDM_FUSE_GROUPING[0], why


@pytest.mark.parametrize("fuse", sorted(TDM_FUSE_GROUPING))
@pytest.mark.parametrize("why,override", DECLINES + (("(none)", {}),))
def test_mechanism_agrees_with_the_grouping_by_construction(fuse, why, override):
    state = ks(fuse=fuse, **override)
    gate = decoupledThickGateRelaxation(state)
    if gate is None:
        return
    separates = tdmSeparateABDescriptors(state)
    assert (gate.mechanism == DCP_THICK_GATE_TOKENS) is separates, why


def test_token_path_requires_a_second_token_stream():
    assert decoupledThickGateRelaxation(ks(fuse=1, enableTDMA=False)) is None
    assert decoupledThickGateRelaxation(ks(fuse=1, enableTDMB=False)) is None


@pytest.mark.parametrize("name", sorted(TDM_GROUPS))
@pytest.mark.parametrize("pgrA,pgrB", [(3, 2), (2, 3), (4, 2)])
def test_a_thin_side_deeper_than_one_block_earns_nothing_on_any_row(
        name, pgrA, pgrB, monkeypatch):
    monkeypatch.setattr(TF, "tdmGrouping", lambda _s: TDM_GROUPS[name])
    assert decoupledThickGateRelaxation(ks(pgrA=pgrA, pgrB=pgrB)) is None


@pytest.mark.parametrize("name", sorted(TDM_GROUPS))
@pytest.mark.parametrize("pgrA,pgrB,shape", PAIRS)
def test_the_token_pass_predicate_names_exactly_the_tokens_mechanism(
        name, pgrA, pgrB, shape, monkeypatch):
    monkeypatch.setattr(TF, "tdmGrouping", lambda _s: TDM_GROUPS[name])
    assert dcpThickGateFromTokenPasses(ks(pgrA=pgrA, pgrB=pgrB)) is (
        shape == "divergent" and ROW_SEPARATES_AB[name])


GATE = ["s_wait_tensorcnt 0", "s_barrier_signal -1", "s_barrier_wait -1"]


READS = ["ds_load_b128 v[0:3], v[64] offset:128",
         "ds_load_b64 v[4:5], v[65] offset:512"]


MATH = ["v_wmma_scale_f32_16x16x128_f8f6f4 v[0:7], v[8:23], v[24:31], 0"]


FILL = ["tensor_load_to_lds s[0:3], s[8:15]"]


def site(label, *body):
    """One fill-end label and the lines the schedule left under it."""
    return ["label_%s:" % label] + [line for part in body for line in part]


def asm(*blocks):
    """Those blocks as the one string the pass is handed."""
    return "".join(line + "\n" for block in blocks for line in block)


TAIL = "InitCIterWmma_target_0"


# ---------------------------------------------------------------------------
# Auto retries only DCP_LDS_CAPACITY_REFUSED.
# ---------------------------------------------------------------------------
def test_auto_pair_ranking_is_ordered_by_estimate_and_holds_only_feasible_pairs():
    state = _postConversionState()
    ranking = pgrAutoPairRanking(2, state, _F8F4)
    assert set(ranking) == {(2, 2), (2, 1), (1, 2)}
    probe = dict(state, MacroTile0=64, MacroTile1=256)
    sizes = []
    for pgrA, pgrB in ranking:
        probe["PrefetchGlobalReadA"], probe["PrefetchGlobalReadB"] = pgrA, pgrB
        sizes.append(decouplePGRLdsBytesEstimate(probe, _F8F4))
    assert sizes == sorted(sizes, reverse=True)
    assert all(size <= state["MaxLDS"] for size in sizes)


def test_auto_pair_ranking_drops_the_candidates_a_cap_excludes():
    wide = pgrAutoPairRanking(2, _postConversionState(), _F8F4)
    narrow = pgrAutoPairRanking(2, _postConversionState(MaxLDS=90000), _F8F4)
    assert narrow and len(narrow) < len(wide)
    assert narrow == [pair for pair in wide if pair in narrow]
    assert pgrAutoPairRanking(2, _postConversionState(MaxLDS=1024), _F8F4) == []


def test_resolve_auto_skip_walks_the_ranking_in_order():
    ranking = pgrAutoPairRanking(2, _postConversionState(), _F8F4)
    assert len(ranking) > 1, "expected ranking longer than 1"
    for skip, expected in enumerate(ranking):
        state = _postConversionState(PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1)
        assert resolvePrefetchGlobalReadSpecialValues(state, skip) is None
        assert (state["PrefetchGlobalReadA"], state["PrefetchGlobalReadB"]) == expected


def test_resolve_auto_skip_past_the_ranking_reports_the_same_no_fit():
    ranking = pgrAutoPairRanking(2, _postConversionState(), _F8F4)
    exhausted = _postConversionState(PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1)
    nothingFits = _postConversionState(PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1,
                                       MaxLDS=1024)
    reason = resolvePrefetchGlobalReadSpecialValues(exhausted, len(ranking))
    assert reason == resolvePrefetchGlobalReadSpecialValues(nothingFits, 0)
    assert "no LDS-feasible pair" in reason
    assert exhausted["PrefetchGlobalReadA"] == -1


@pytest.mark.parametrize("state, requested", [
    (dict(PrefetchGlobalRead=2, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1), True),
    (dict(PrefetchGlobalRead=2, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=2), True),
    (dict(PrefetchGlobalRead=2, PrefetchGlobalReadA=2, PrefetchGlobalReadB=-1), True),
    # The bare scalar asks for nothing, so there is no ranking to step.
    (dict(PrefetchGlobalRead=-1), False),
    (dict(PrefetchGlobalRead=2, PrefetchGlobalReadA=2, PrefetchGlobalReadB=1), False),
    (dict(PrefetchGlobalRead=2), False),
    # Below two the keys are dropped rather than searched, so there is no
    # ranking to step through.
    (dict(PrefetchGlobalRead=1, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1), False),
    (dict(PrefetchGlobalRead=0, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1), False),
    # One-sided keys are rejected, never searched.
    (dict(PrefetchGlobalRead=2, PrefetchGlobalReadA=-1), False),
])
def test_pgr_auto_pair_requested(state, requested):
    assert pgrAutoPairRequested(state) is requested


# Estimate 327680 vs derived 332800 at this BBS tile.
_LDS_WITNESSES = [
    ([16, 16, 32, 1, 1, 8, 4, 2, 2], 256, (1, 2)),
    ([16, 16, 32, 1, 1, 4, 8, 2, 2], 256, (2, 1)),
]


def _bbsWitness(**overrides):
    params = dict(
        ProblemType={"MacDataTypeA": "B", "MacDataTypeB": "B", "DataType": "B",
                     "DestDataType": "B", "ComputeDataType": "s",
                     "MXBlockA": 0, "MXBlockB": 0},
        DepthU=256,
        MaxLDS=327680,
        LDSTrInst=False,
    )
    params.update(overrides)
    return params


@pytest.mark.parametrize("mi, depthU, expected", _LDS_WITNESSES)
def test_solution_auto_steps_past_a_pair_the_lds_check_refuses(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, mi, depthU, expected):
    refused, refusedOut = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=mi, DepthU=depthU,
        PrefetchGlobalReadA=expected[1], PrefetchGlobalReadB=expected[0]))
    assert refused.get("Valid") is False, refusedOut
    assert "bytes of LDS" in refusedOut, refusedOut

    auto, autoOut = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=mi, DepthU=depthU,
        PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1))
    assert auto.get("Valid") is True, autoOut
    assert (auto["PrefetchGlobalReadA"], auto["PrefetchGlobalReadB"]) == expected
    assert auto["LdsNumBytes"] <= auto["MaxLDS"]


@pytest.mark.parametrize("mi, depthU, expected", _LDS_WITNESSES)
def test_solution_auto_matches_the_same_pair_written_out(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, mi, depthU, expected):
    auto, autoOut = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=mi, DepthU=depthU,
        PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1))
    assert auto.get("Valid") is True, autoOut
    explicit, _ = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=mi, DepthU=depthU,
        PrefetchGlobalReadA=expected[0], PrefetchGlobalReadB=expected[1]))
    assert explicit.get("Valid") is True
    assert dict(auto) == dict(explicit)


def test_solution_auto_exhausting_the_ranking_still_rejects(
        _gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=[16, 16, 32, 1, 1, 8, 4, 2, 2], MaxLDS=40960,
        PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1))
    assert sol.get("Valid") is False, out


def test_solution_auto_does_not_retry_an_unrelated_rejection(
        _gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=[16, 16, 32, 1, 1, 8, 4, 2, 2], StreamK=3, StreamKForceDPOnly=1,
        ReuseAcrossPersistent=1, GlobalSplitU=0, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1))
    assert sol.get("Valid") is False, out
    assert "does not support ReuseAcrossPersistent=1" in out, out


@pytest.mark.parametrize("strategy, cluster, ok", [
    ("DataParallel", [1, 1], True), ("DataParallel", [4, 1], True), ("DataParallel", [1, 4], True),
    ("DataParallel", [2, 4], True), ("DataParallel", [4, 4], True), ("StreamK", [1, 1], True),
    ("StreamK", [2, 1], True), ("StreamK", [1, 2], True), ("StreamK", [4, 4], True),
    ("DataParallel", [8, 1], False), ("StreamK", [2, 2], False)])
def test_thin_first_persistent_cluster_shapes(strategy, cluster, ok):
    from tensilelite.Components.DecouplePGR import dcpThinFirstPersistentReason

    ks = {"TileProcessingStrategy": strategy, "WorkAssignment": "StaticGrid", "ClusterDim": cluster,
          "StreamK": 0, "StreamKForceDPOnly": 0, "StreamKAtomic": 0, "DebugStreamK": 0,
          "PrefetchAcrossPersistent": 0, "ReuseAcrossPersistent": 0}
    reason = dcpThinFirstPersistentReason(ks)
    assert (reason is None) == ok, reason
    if not ok:
        assert "with a persistent strategy" in reason, reason


def test_solution_derivation_leaves_no_capacity_marker_behind(
        _gp_gfx1250, gfx1250_iim, assembler, capsys):
    from tensilelite.SolutionStructs.Solution import Solution

    for maxLds in (327680, 40960):
        sol, _ = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
            MatrixInstruction=[16, 16, 32, 1, 1, 8, 4, 2, 2], MaxLDS=maxLds,
            PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1))
        assert Solution.DCP_LDS_CAPACITY_REFUSED not in sol


# ---------------------------------------------------------------------------
# Which ScheduleIterAlg can carry a divergent pair.
# ---------------------------------------------------------------------------


def _dcpEmittedFillsAndGates(asm):
    """([(line, label, side)] fill labels, [(line, count)] gates) of emitted text."""
    fills, gates = [], []
    for i, line in enumerate(asm.splitlines()):
        fill = re.match(r"\s*(label_Dcp(?:Early|Late)Fill([AB])(?:End)?)\s*:", line)
        if fill:
            fills.append((i, fill.group(1), fill.group(2)))
        gate = re.match(r"\s*s_wait_tensorcnt\s+(\d+)(?:\s|$)", line)
        if gate:
            gates.append((i, int(gate.group(1))))
    return fills, gates


def _dcpSolutionModule():
    """The Solution *module*. Importing the class of the same name makes monkeypatch a no-op."""
    import importlib

    return importlib.import_module("tensilelite.SolutionStructs.Solution")


# Divergent pairs on TDMFuse 1 with HalfPLR, on TDMFuse 1-3 without MX and on TDMFuse 2/3 with both scales.
_LATE_FILL_MX = {"both": (32, 32), "none": (0, 0), "A only": (32, 0), "B only": (0, 32)}


@pytest.mark.parametrize("pgrA, pgrB, thin", [(1, 2, "A"), (2, 1, "B")])
@pytest.mark.parametrize("numWaves", [1, 2, 4])
@pytest.mark.parametrize("mx", sorted(_LATE_FILL_MX))
@pytest.mark.parametrize("fuse", sorted(TDM_FUSE_GROUPING))
def test_late_fill_moves_the_thin_set_where_a_and_b_have_sets_of_their_own(
        fuse, mx, numWaves, pgrA, pgrB, thin):
    mxA, mxB = _LATE_FILL_MX[mx]
    state = ks(fuse, pgrA, pgrB, NumWaves=numWaves,
               ProblemType={"MXBlockA": mxA, "MXBlockB": mxB})
    if numWaves == 1 or fuse in (0, 4):
        # Neither the default nor the staggered row gives A and B independent sets.
        expected = None
    else:
        # One set per LDS side, a riding scale with its host set: each side advances in its own module.
        expected = ("globalReadIncrement%s" % thin,)
    assert DP.dcpLateFillIncrements(state, thin) == expected


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _CLUSTER_PAIRS)
@pytest.mark.parametrize("mx", sorted(_LATE_FILL_MX))
def test_divergent_pair_is_rejected_at_tdmfuse_0(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, mx, pgrA, pgrB, clusterDim, thin, clustered):
    mxA, mxB = _LATE_FILL_MX[mx]
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=0, ClusterDim=clusterDim if clustered else [1, 1],
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB,
                       ProblemType={"MacDataTypeB": "F8", "MXBlockA": mxA, "MXBlockB": mxB})
    # At TDMFuse 0 one descriptor set per wave carries A on some waves and B on the others.
    assert sol.get("Valid") is not True
    assert "needs TDMFuse 1-3: at TDMFuse 0 A and B share one descriptor set per wave" in out, out


@pytest.mark.parametrize("tdmFuse", [0, 1, 2, 3])
@pytest.mark.parametrize("mx", sorted(_LATE_FILL_MX))
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_no_accepted_divergent_pair_folds_its_k_tail(_gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mx,
                                                       tdmFuse):
    mxA, mxB = _LATE_FILL_MX[mx]
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB, AssertSummationElementMultiple=1,
                       ProblemType={"MacDataTypeB": "F8", "MXBlockA": mxA, "MXBlockB": mxB})
    # The thin-first schedule keeps the K tail in its tail loop; folding the tail needs its own design first.
    assert not (sol.get("Valid") is True and sol.get("_TailFolding")), out


# A persistent tile starts mid-K under StreamK and the reuse path carries a tile's state into the next one: a
# divergent pair keeps its K tail in the tail loop there as well.
@pytest.mark.parametrize("strategy, reuse", [("DataParallel", 0), ("DataParallel", 1), ("StreamK", 0)])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_no_persistent_divergent_pair_folds_its_k_tail(_gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB,
                                                      strategy, reuse):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, TileProcessingStrategy=strategy,
                       ReuseAcrossPersistent=reuse, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB,
                       AssertSummationElementMultiple=1)
    assert not (sol.get("Valid") is True and sol.get("_TailFolding")), out


def test_tail_folding_shows_on_an_equal_pair_at_tdmfuse_0_without_mx_scales(_gp_gfx1250, gfx1250_iim, assembler,
                                                                             capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=0, PrefetchGlobalRead=2, PrefetchGlobalReadA=2,
                       PrefetchGlobalReadB=2, AssertSummationElementMultiple=1, ProblemType=_UNSCALED)
    assert sol.get("Valid") is True and sol.get("_TailFolding") is True, out


_UNSCALED = {"MacDataTypeB": "F8", "MXBlockA": 0, "MXBlockB": 0}


def _assertRiderTakesItsOwnMask(asm, rider):
    """A scale riding the other data tensor's set multicasts along its own tensor's axis, or not at all."""
    masks = re.findall(r"^s_or_b32 s\[sgprtdm%s\w*Group1\], \S+, s\[sgprMulticastMask(\w)\]" % rider, asm, re.M)
    assert all(side == rider[-1] for side in masks), masks


# A riding scale has a wave of its own in its host's set: its Group1 takes its own tensor's multicast mask, and the
# one cluster handshake a trip leads the single-buffered refill whichever side carries it.
@pytest.mark.parametrize("clusterDim", [[2, 1], [4, 1], [1, 2], [1, 4], [2, 4], [4, 4]])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
@pytest.mark.parametrize("tdmFuse", [2, 3])
def test_riding_mx_scale_runs_under_every_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True and DP.dcpRidingScale(sol) and sol["ClusterBarrier"], out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    _assertOneHandshakeLeadsTheThinRefill(asm, "A" if pgrA < pgrB else "B")
    _assertRiderTakesItsOwnMask(asm, DP.dcpRidingScale(sol))


# (TDMFuse, unscaled tensor): a lone scale can only share its own data tensor's set.
_ONE_SCALE_OWN_SET = [(f, u) for f in (1, 2, 3) for u in ("MXBlockA", "MXBlockB")]


def _one_scale_on_peer_rejected(sol, out, fuse, unscaled):
    if (fuse, unscaled) in ((2, "MXBlockA"), (3, "MXBlockB")):
        assert sol.get("Valid") is False and "a set no descriptor grouping names" in out, out
        return True
    return False


@pytest.mark.parametrize("tdmFuse, unscaled", _ONE_SCALE_OWN_SET)
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_runs_with_one_mx_scale_on_its_own_set(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, tdmFuse, unscaled):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB, ProblemType={"MacDataTypeB": "F8", unscaled: 0})
    if _one_scale_on_peer_rejected(sol, out, tdmFuse, unscaled):
        return
    assert sol.get("Valid") is True and DP.dcpThinFirst(sol), out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs
    # Each data tensor's set advances only after its own fill.
    loop = asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]
    for tc in ("A", "B"):
        fills = [m.start() for m in re.finditer(r"^tensor_load_to_lds s\[sgprtdm%sGroup0:" % tc, loop, re.M)]
        advances = [m.start() for m in re.finditer(r"^s_add_u(?:32|64) s\[sgprtdm%sGroup0\+2" % tc, loop, re.M)]
        assert len(fills) == 1 and advances and fills[0] < min(advances), (tc, fills, advances)


def _assertOneHandshakeLeadsTheThinRefill(asm, thin):
    """One cluster handshake a trip: its signal and its wait both ahead of the single-buffered refill."""
    loop = asm.split("label_LoopBeginL:", 1)[1].split("label_LoopEndL:", 1)[0]
    lines = [line.split("//")[0].strip() for line in loop.splitlines()]
    signals = [i for i, line in enumerate(lines) if line == "s_barrier_signal -3"]
    waits = [i for i, line in enumerate(lines) if line == "s_barrier_wait -3"]
    fill = [i for i, line in enumerate(lines) if line.startswith("tensor_load_to_lds s[sgprtdm%sGroup0" % thin)]
    assert len(signals) == len(waits) == len(fill) == 1, (signals, waits, fill)
    assert signals[0] < waits[0] < fill[0], (signals, waits, fill)


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _CLUSTER_PAIRS)
@pytest.mark.parametrize("tdmFuse, unscaled", _ONE_SCALE_OWN_SET)
def test_thin_first_with_one_mx_scale_handshakes_at_the_thin_refill_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, unscaled, pgrA, pgrB, clusterDim, thin):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB,
                       ProblemType={"MacDataTypeB": "F8", unscaled: 0})
    if _one_scale_on_peer_rejected(sol, out, tdmFuse, unscaled):
        return
    assert sol.get("Valid") is True and sol["ClusterBarrier"], out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    _assertOneHandshakeLeadsTheThinRefill(asm, thin)


@pytest.mark.parametrize("clusterDim", [[2, 1], [4, 1], [1, 2], [1, 4], [2, 4], [4, 4]])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_unscaled_thin_first_handshakes_at_the_thin_refill_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, ProblemType=_UNSCALED)
    assert sol.get("Valid") is True and DP.dcpThinFirst(sol) and sol["ClusterBarrier"], out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    _assertOneHandshakeLeadsTheThinRefill(asm, "A" if pgrA < pgrB else "B")


# Two waves at TDMFuse 2/3 with MX scales on both tensors stash one scale; HalfPLR stays off there.
@pytest.mark.parametrize("tdmFuse, pgrA, pgrB, mi", [(2, 1, 2, [16, 16, 128, 1, 1, 2, 4, 2, 1]),
                                                     (3, 2, 1, [16, 16, 128, 1, 1, 4, 2, 1, 2])])
@pytest.mark.parametrize("halfPLR", [1, 2, 3])
def test_two_wave_stash_rejects_halfplr(_gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, mi,
                                        halfPLR):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=mi, TDMFuse=tdmFuse, HalfPLR=halfPLR,
                       InitCIterWmma=1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is not True
    assert "needs HalfPLR=0 with a stashed MX scale" in out, out


# At [1, 1] the riding scale is read with its set's side and HalfPLR moves the single-buffered refill to the end of
# the trip, so TDMFuse 2/3 with MX scales on both tensors take every HalfPLR value.
_BOTH_SCALE_HALFPLR = [(fuse, pgrA, pgrB, halfPLR) for fuse in (2, 3)
                       for pgrA, pgrB in sorted({(a, b) for a, b, _, _ in _CLUSTER_PAIRS}) for halfPLR in (1, 2, 3)]
# Under a cluster only the single-buffered side's HalfPLR (A bit 0, B bit 1) passes the cluster rules.
_BOTH_SCALE_HALFPLR_CLUSTER = [(fuse, pgrA, pgrB, clusterDim, 1 if thin == "A" else 2) for fuse in (2, 3)
                               for pgrA, pgrB, clusterDim, thin in _CLUSTER_PAIRS if not (thin == "A" and fuse == 3)]


@pytest.mark.parametrize("tdmFuse, pgrA, pgrB, halfPLR", _BOTH_SCALE_HALFPLR)
def test_both_scale_divergent_pair_opens_halfplr_at_tdmfuse_2_and_3(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, halfPLR):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=[1, 1], HalfPLR=halfPLR,
                       InitCIterWmma=1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True and DP.dcpThinFirst(sol), out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs
    assert _halfPlrUnmasked(asm) == [] and _halfPlrUnmasked(_withoutLoopMasks(asm))


@pytest.mark.parametrize("tdmFuse, pgrA, pgrB, clusterDim, halfPLR", _BOTH_SCALE_HALFPLR_CLUSTER)
def test_both_scale_divergent_pair_with_halfplr_stays_rejected_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, halfPLR):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       HalfPLR=halfPLR, InitCIterWmma=1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is not True
    assert "needs ClusterDim [1, 1] with HalfPLR=" in out, out


# Without MX scales TDMFuse 2/3 open HalfPLR: any value at [1,1], the single-buffered side's under a cluster.
_UNSCALED_HALFPLR = (
    [(fuse, pgrA, pgrB, [1, 1], thin, halfPLR) for fuse in (2, 3) for pgrA, pgrB, _, thin in _CLUSTER_PAIRS
     for halfPLR in (1, 2, 3)]
    + [(fuse, pgrA, pgrB, clusterDim, thin, 1 if thin == "A" else 2) for fuse in (2, 3)
       for pgrA, pgrB, clusterDim, thin in _CLUSTER_PAIRS])


@pytest.mark.parametrize("tdmFuse, pgrA, pgrB, clusterDim, thin, halfPLR",
                         [(f, 1, 2, [1, 1], "A", 2) for f in (2, 3)] + [(f, 2, 1, [1, 1], "B", 1) for f in (2, 3)])
def test_unscaled_divergent_pair_opens_halfplr_at_tdmfuse_2_and_3(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, thin, halfPLR):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       HalfPLR=halfPLR, InitCIterWmma=1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB,
                       ProblemType=_UNSCALED)
    assert sol.get("Valid") is True, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs
    assert _halfPlrUnmasked(asm) == [] and _halfPlrUnmasked(_withoutLoopMasks(asm))


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _CLUSTER_PAIRS)
@pytest.mark.parametrize("tdmFuse", [2, 3])
def test_unscaled_divergent_pair_with_halfplr_stays_rejected_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, thin):
    thick = "B" if thin == "A" else "A"
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       HalfPLR=2 if thick == "B" else 1, InitCIterWmma=1, PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB, ProblemType=_UNSCALED)
    assert sol.get("Valid") is not True
    assert "needs ClusterDim [1, 1] with HalfPLR=" in out, out


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _CLUSTER_PAIRS)
@pytest.mark.parametrize("tdmFuse", [2])
def test_divergent_pair_takes_a_global_split_u(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, thin, clustered):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, GlobalSplitU=3,
                       ClusterDim=clusterDim if clustered else [1, 1], PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    assert (sol["GlobalSplitU"], sol["GlobalSplitUAlgorithm"]) == (3, "MultipleBuffer"), out
    assert sol["InternalSupportParams"]["SupportUserGSU"] is True
    # A cluster forces round robin only together with the GL2 prefetch.
    assert bool(sol["GlobalSplitUWorkGroupMappingRoundRobin"]) == (clustered and sol["PrefetchGL2"] > 0)
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs


@pytest.mark.parametrize("tdmFuse", [1])
@pytest.mark.parametrize("pgrA, pgrB, mi, depthU", _SEGMENT_INTERLEAVE_PAIRS)
def test_auto_segment_interleave_takes_the_divergent_layout(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, depthU, tdmFuse):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=mi, DepthU=depthU, TDMFuse=tdmFuse,
                       LDSTrInst=False, LDSSegmentInterleave=-1, PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    assert sol["LDSSegmentInterleave"] == 1, out
    assert sol["LDSSegInterleaveOffsets"]["activeTC"] == ("A" if pgrA < pgrB else "B")


@pytest.mark.parametrize("tdmFuse, rider", [(2, "MXSB"), (3, "MXSA")])
@pytest.mark.parametrize("pgrA, pgrB, mi, depthU", _SEGMENT_INTERLEAVE_PAIRS)
def test_divergent_segment_interleave_refuses_a_riding_scale(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, depthU, tdmFuse, rider):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=mi, DepthU=depthU, TDMFuse=tdmFuse,
                       LDSTrInst=False, LDSSegmentInterleave=1, PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is not True
    assert "TDMFuse=%d puts %s in the other tensor's blocks" % (tdmFuse, rider) in out, out


# bf16 without MX scales, the single-buffered tensor on [4,1] (A) or [1,4] (B).
_UNSCALED_SEGMENT_INTERLEAVE = [(1, 2, [16, 16, 32, 1, 1, 2, 8, 4, 1], "VectorWidthA"),
                                (2, 1, [16, 16, 32, 1, 1, 8, 2, 1, 4], "VectorWidthB")]


@pytest.mark.parametrize("tdmFuse", [2, 3])
@pytest.mark.parametrize("pgrA, pgrB, mi, vw", _UNSCALED_SEGMENT_INTERLEAVE)
def test_unscaled_divergent_segment_interleave_opens_at_tdmfuse_2_and_3(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, vw, tdmFuse):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=mi, TDMFuse=tdmFuse, LDSSegmentInterleave=1, PrefetchGlobalReadA=pgrA,
        PrefetchGlobalReadB=pgrB, **{vw: 2}))
    assert sol.get("Valid") is True and sol["LDSSegmentInterleave"] == 1, out
    assert sol["LDSSegInterleaveOffsets"]["activeTC"] == ("A" if pgrA < pgrB else "B")
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs



@pytest.mark.parametrize("tdmFuse", [1, 2, 3])
@pytest.mark.parametrize("pgrA, pgrB, mi, vw", _UNSCALED_SEGMENT_INTERLEAVE)
def test_thin_first_runs_without_mx_scales(_gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, vw, tdmFuse):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=mi, TDMFuse=tdmFuse, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, **{vw: 2}))
    assert sol.get("Valid") is True and DP.dcpThinFirst(sol), out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs
    # Every wave carries a set per side, and each set advances only after its own fill.
    loop = asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]
    for tc in ("A", "B"):
        fills = [m.start() for m in re.finditer(r"^tensor_load_to_lds s\[sgprtdm%sGroup0:" % tc, loop, re.M)]
        advances = [m.start() for m in re.finditer(r"^s_add_u(?:32|64) s\[sgprtdm%sGroup0\+2" % tc, loop, re.M)]
        assert len(fills) == 1 and advances and fills[0] < min(advances), (tc, fills, advances)


@pytest.mark.parametrize("pgrA, pgrB, mi, vw", _UNSCALED_SEGMENT_INTERLEAVE)
def test_thin_first_without_mx_scales_handshakes_at_the_thin_refill_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, vw):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=mi, TDMFuse=1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB,
        ClusterDim=[2, 1] if pgrA < pgrB else [1, 2], InitCIterWmma=0, **{vw: 2}))
    assert sol.get("Valid") is True and sol["ClusterBarrier"], out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    _assertOneHandshakeLeadsTheThinRefill(asm, "A" if pgrA < pgrB else "B")

_TWO_WAVE_PAIRS = [(1, 2, [1, 1], "A"), (1, 2, [2, 1], "A"), (1, 2, [4, 1], "A"),
                   (2, 1, [1, 1], "B"), (2, 1, [1, 2], "B"), (2, 1, [1, 4], "B")]


@pytest.mark.parametrize("scheduleIterAlg", [0, 4])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _TWO_WAVE_PAIRS)
@pytest.mark.parametrize("tdmFuse", [2, 3])
def test_two_wave_both_scale_divergent_pair_opens_at_tdmfuse_2_and_3(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, thin, scheduleIterAlg):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=[16, 16, 128, 1, 1, 2, 4, 2, 1],
                       WorkGroup=[32, 2, 1], TDMFuse=tdmFuse, ClusterDim=clusterDim, ScheduleIterAlg=scheduleIterAlg,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    owner = "A" if tdmFuse == 2 else "B"
    if scheduleIterAlg != 4:
        expected = "needs ScheduleIterAlg=4"
    elif clusterDim != [1, 1]:
        expected = _STASH_UNDER_A_CLUSTER
    elif owner != thin:
        expected = _STASH_ON_THE_DOUBLE_BUFFERED_SET % (tdmFuse, owner)
    else:
        expected = None
    if expected:
        assert sol.get("Valid") is not True and expected in out, out
        return
    assert sol.get("Valid") is True and sol["NumWaves"] == 2, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    _assertStashAdvancesWithItsSet(asm, owner)
    _assertStashedKernelAssembles(asm)


# With both scales TDMFuse 0 takes ScheduleIterAlg 4 only. Under a cluster HalfPLR at TDMFuse 1 needs
# InitCIterWmma 1 and may halve only the single-buffered side.
_TWO_WAVE_ARMS = [(1, 0), (1, 4)]


@pytest.mark.parametrize("halfPLR, initCIterWmma", list(itertools.product([0, 1, 2, 3], [0, 1])))
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _TWO_WAVE_PAIRS)
@pytest.mark.parametrize("tdmFuse, scheduleIterAlg", _TWO_WAVE_ARMS)
def test_two_wave_both_scale_divergent_pair_emits_under_a_cluster_at_tdmfuse_1(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, scheduleIterAlg, pgrA, pgrB, clusterDim, thin,
        halfPLR, initCIterWmma):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=[16, 16, 128, 1, 1, 2, 4, 2, 1],
                       WorkGroup=[32, 2, 1], TDMFuse=tdmFuse, ClusterDim=clusterDim, ScheduleIterAlg=scheduleIterAlg,
                       HalfPLR=halfPLR, InitCIterWmma=initCIterWmma, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    thick, expected = "B" if thin == "A" else "A", None
    if scheduleIterAlg != 4:
        expected = "needs ScheduleIterAlg=4"
    elif halfPLR and clusterDim != [1, 1]:
        expected = "needs ClusterDim [1, 1] with HalfPLR=%d" % halfPLR
    if expected:
        assert sol.get("Valid") is not True and expected in out, out
        return
    assert sol.get("Valid") is True and sol["NumWaves"] == 2, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    if halfPLR:
        assert _halfPlrUnmasked(asm) == [] and _halfPlrUnmasked(_withoutLoopMasks(asm))


@pytest.mark.parametrize("depthU", [512, 1024])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse",
                         [(1, 2, [2, 1], "A", 2), (1, 2, [4, 1], "A", 2), (2, 1, [1, 2], "B", 1)])
def test_two_wave_both_scale_divergent_pair_emits_under_a_cluster_at_a_deeper_depthu(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse, depthU):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=[16, 16, 128, 1, 1, 2, 4, 2, 1],
                       WorkGroup=[32, 2, 1], DepthU=depthU, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       ScheduleIterAlg=4, InitCIterWmma=0, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    if tdmFuse >= 2:
        assert sol.get("Valid") is not True and _STASH_UNDER_A_CLUSTER in out, out
        return
    assert sol.get("Valid") is True and sol["NumWaves"] == 2, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _CLUSTER_PAIRS)
def test_unscaled_divergent_pair_is_rejected_at_tdmfuse_0(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, clustered):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=0, ClusterDim=clusterDim if clustered else [1, 1],
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, ProblemType=_UNSCALED)
    assert sol.get("Valid") is not True and "needs TDMFuse 1-3" in out, out

# Tiles on which only one divergent pair fits LDS: A single-buffered on 256x128, B on 128x256.
_AUTO_CLUSTER_WITNESSES = [([16, 16, 32, 1, 1, 8, 4, 2, 2], (1, 2), [2, 1], [1, 2]),
                           ([16, 16, 32, 1, 1, 4, 8, 2, 2], (2, 1), [1, 2], [2, 1])]


def _stashedPrologueRawViolations(asm):
    """Stashed TDM members whose first read ahead of the main loop no tensorcnt wait and barrier cover.

    Follows the carrying wave, past the NULL load the other waves issue. The first read takes the copy of the member's
    first stashed load: the last s_wait_tensorcnt N ahead of it must leave that load out of the N youngest loads, and a
    barrier wait must follow that wait.
    """
    code = [line.split("//")[0].strip() for line in asm.splitlines()]
    problems = []
    for tc in sorted(set(re.findall(r"^label_TDMStashed(\w+?)Null(?:_\d+)?:", asm, re.M))):
        issued, skip, wait, barrier, stash = 0, False, None, False, None
        for line in code:
            if line == "label_openLoopL:":
                problems.append("%s is not read ahead of the main loop" % tc)
                break
            if re.match(r"label_TDMStashed\w+Null(_\d+)?:$", line):
                skip = True
            elif re.match(r"label_TDMStashed\w+End(_\d+)?:$", line):
                skip = False
            elif skip:
                continue
            elif line.startswith("tensor_load_to_lds"):
                issued += 1
                if stash is None and line.startswith("tensor_load_to_lds s[sgprtdm%sGroup0" % tc):
                    stash = issued
            elif line.startswith("s_wait_tensorcnt"):
                wait, barrier = (int(line.split()[1], 0), issued), False
            elif line.startswith("s_barrier_wait"):
                barrier = True
            elif stash and line.startswith("ds_load") and "v[vgprLocalReadAddr%s+" % tc in line:
                if wait is None or wait[1] < stash or wait[0] > wait[1] - stash or not barrier:
                    problems.append("%s read before its stashed load (TDM load %d) is waited for: %s, wait %s"
                                    % (tc, stash, line, wait))
                break
        else:
            problems.append("%s: no label_openLoopL" % tc)
    return problems


def _stashedLoadTokenMismatches(asm, owner):
    """Stashed MXSB loads whose LDS tokens differ from those of the nearest earlier load of `owner`'s set.

    Returns how many stashed loads there are (the carrying wave's and the other waves' NULL load) and the mismatches.
    """
    setTokens, count, mismatches = None, 0, []
    for line in asm.splitlines():
        if line.startswith("tensor_load_to_lds s[sgprtdm%sGroup0" % owner):
            setTokens = set(re.findall(r"sync LDS ?(\d+)", line))
        elif line.startswith("tensor_load_to_lds s[sgprtdmMXSBGroup0"):
            count += 1
            tokens = set(re.findall(r"sync LDS ?(\d+)", line))
            if not tokens or tokens != setTokens:
                mismatches.append("stashed load %d carries %s, the load of %s's set before it %s"
                                  % (count, sorted(tokens), owner, sorted(setTokens or ())))
    return count, mismatches


def _stashedMaskXors(asm):
    """(Group1, mask) of every multicast-mask XOR ahead of each stashed MXSB load on the wave that carries it."""
    issues, xors = [], None
    for line in asm.splitlines():
        code = line.split("//")[0].strip()
        if re.match(r"s_cbranch_scc[01] label_TDMStashedMXSBNull", code):
            xors = []
        elif xors is not None and code.startswith("tensor_load_to_lds s[sgprtdmMXSBGroup0"):
            issues.append(xors)
            xors = None
        elif xors is not None and code.startswith("s_xor_b32") and "MulticastMask" in code:
            group1, _, mask = re.findall(r"s\[sgpr(\w+)\]", code)
            xors.append((group1, mask))
    return issues


def _stashedScaleAsm(gfx1250_iim, assembler, capsys, **overrides):
    """Emit the 2-wave shape with both MX scales whose MXSB issues through a stash at TDMFuse 2/3."""
    params = dict(MatrixInstruction=[16, 16, 128, 1, 1, 2, 4, 2, 1], WorkGroup=[32, 2, 1], ClusterDim=[1, 1])
    params.update(overrides)
    sol, out = _derive(gfx1250_iim, assembler, capsys, **params)
    assert sol.get("Valid") is True and sol["NumWaves"] == 2, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    assert "label_TDMStashedMXSBNull:" in asm
    return asm


def _assertStashedLoadTokens(asm, tdmFuse):
    """Each stashed load carries the token of its set's load, MXSB's reads wait on tokens the stashed loads carry, and
    the first read waits for the first stashed load."""
    stashes, mismatches = _stashedLoadTokenMismatches(asm, "A" if tdmFuse == 2 else "B")
    assert stashes and not mismatches, mismatches
    lines = asm.splitlines()
    loads = {t for line in lines if line.startswith("tensor_load_to_lds s[sgprtdmMXSBGroup0")
             for t in re.findall(r"sync LDS ?(\d+)", line)}
    reads = {t for line in lines if line.startswith("ds_load") and "v[vgprLocalReadAddrMXSB+" in line
             for t in re.findall(r"sync LDS ?(\d+)", line)}
    assert reads and reads <= loads, (loads, reads)
    assert _stashedPrologueRawViolations(asm) == []
    assert _stashedPrologueRawViolations(re.sub(r"^s_wait_tensorcnt \w+", "s_wait_tensorcnt 15", asm, flags=re.M))


def _assertStashedKernelAssembles(asm):
    """Assemble the kernel: an SGPR freed before the stash rewrite names it passes every text check.

    Skips only when tool discovery finds no assembler: assert_assembles also skips on any other error building one.
    """
    import config_harness

    try:
        config_harness._guard_assembler()
    except FileNotFoundError as exc:
        pytest.skip("ROCm assembler unavailable: %s" % exc)
    config_harness.assert_assembles(asm, "stashed scale kernel")


def _assertStashAdvancesWithItsSet(asm, owner):
    """In the loop the stashed MXSB's address advances once, after its set's refill and its own load, ahead of the
    double-buffered refill: advancing with the other side would move it a tile early or late."""
    loop = asm.split("label_LoopBeginL:", 1)[1].split("label_LoopEndL:", 1)[0]
    lines = [line.split("//")[0].strip() for line in loop.splitlines()]
    def at(pattern):
        return [i for i, line in enumerate(lines) if re.match(pattern, line)]
    adv = at(r"s_add_u(32|64) s\[sgprtdmMXSBGroup0\+2")
    fills = at(r"tensor_load_to_lds s\[sgprtdm(%s|MXSB)Group0" % owner)
    thick = at(r"tensor_load_to_lds s\[sgprtdm%sGroup0" % ("B" if owner == "A" else "A"))
    assert len(adv) == 1 and fills and thick and max(fills) < adv[0] < min(thick), (adv, fills, thick)


# On 2 waves MXSB shares wave 1 with MXSA and issues through a stash after its set's load (A's set at TDMFuse 2, B's
# at 3) into the set owner's LDS side, so it carries that load's token: with another side's or another stage's token
# the wait ahead of its first read can miss it. Riding the single-buffered set the stash refills and advances with
# that set; riding the double-buffered set it would need a last-trip NULL fill of its own, so that layout is rejected.
@pytest.mark.parametrize("initCIterWmma", [0, 1])
@pytest.mark.parametrize("tdmFuse", [2, 3])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_stashed_scale_divergent_pair_refills_with_its_single_buffered_set(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, tdmFuse, initCIterWmma):
    owner, thin = ("A" if tdmFuse == 2 else "B"), ("A" if pgrA < pgrB else "B")
    if owner != thin:
        sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=[16, 16, 128, 1, 1, 2, 4, 2, 1],
                           WorkGroup=[32, 2, 1], TDMFuse=tdmFuse, InitCIterWmma=initCIterWmma,
                           PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
        assert sol.get("Valid") is not True and _STASH_ON_THE_DOUBLE_BUFFERED_SET % (tdmFuse, owner) in out, out
        return
    asm = _stashedScaleAsm(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, InitCIterWmma=initCIterWmma,
                           PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    _assertStashedLoadTokens(asm, tdmFuse)
    _assertStashAdvancesWithItsSet(asm, owner)
    _assertStashedKernelAssembles(asm)


# An equal pair has no per-side tokens: its stashed load keeps the global LDS token, which the sets of A and B
# share. Under a cluster both tensors multicast, so around each stashed MXSB load its set's Group1 trades MXSA's
# multicast mask for MXSB's.
@pytest.mark.parametrize("initCIterWmma", [0, 1])
@pytest.mark.parametrize("clusterDim", [[1, 1], [2, 1], [1, 2], [2, 2]])
@pytest.mark.parametrize("tdmFuse", [2, 3])
def test_stashed_scale_load_of_an_equal_pair_keeps_the_global_token(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, clusterDim, initCIterWmma):
    asm = _stashedScaleAsm(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, InitCIterWmma=initCIterWmma,
                           ClusterDim=clusterDim, PrefetchGlobalReadA=2, PrefetchGlobalReadB=2)
    _assertStashedLoadTokens(asm, tdmFuse)
    tokens = {tc: {t for line in asm.splitlines() if line.startswith("tensor_load_to_lds s[sgprtdm%sGroup0" % tc)
                   for t in re.findall(r"sync LDS ?(\d+)", line)} for tc in ("A", "B", "MXSB")}
    assert tokens["A"] == tokens["B"] == tokens["MXSB"] == {"0", "1"}, tokens
    group1 = "tdm%sGroup1" % ("A" if tdmFuse == 2 else "B")
    maskXors = [] if clusterDim == [1, 1] else [(group1, "MulticastMaskA"), (group1, "MulticastMaskB")]
    xors = _stashedMaskXors(asm)
    assert xors and all(x == maskXors for x in xors), xors
    _assertStashedKernelAssembles(asm)


# Under a 1-D cluster the stash stays open for A single-buffered at TDMFuse 2 ([Cs,1]) and for B single-buffered at
# TDMFuse 2/3 with ScheduleIterAlg 0 ([1,Ck]); with cluster barriers in the kernel the same token rules hold.
# Around each stashed MXSB load its set's Group1 trades the resident MXSA's multicast mask for MXSB's, and a scale
# riding the single-buffered set has none.
@pytest.mark.parametrize("initCIterWmma", [0, 1])
@pytest.mark.parametrize("pgrA, pgrB, tdmFuse, clusterDim, scheduleIterAlg, maskXors", [
    (1, 2, 2, [2, 1], 4, [("tdmAGroup1", "MulticastMaskA")]),
    (2, 1, 2, [1, 2], 0, [("tdmAGroup1", "MulticastMaskA"), ("tdmAGroup1", "MulticastMaskB")]),
    (2, 1, 3, [1, 2], 0, [("tdmBGroup1", "MulticastMaskB")])])
def test_stashed_scale_divergent_pair_stays_rejected_under_a_1d_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, tdmFuse, clusterDim, scheduleIterAlg, maskXors,
        initCIterWmma):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=[16, 16, 128, 1, 1, 2, 4, 2, 1],
                       WorkGroup=[32, 2, 1], ClusterDim=clusterDim, TDMFuse=tdmFuse, ScheduleIterAlg=scheduleIterAlg,
                       InitCIterWmma=initCIterWmma, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    expected = "needs ScheduleIterAlg=4" if scheduleIterAlg != 4 else _STASH_UNDER_A_CLUSTER
    assert sol.get("Valid") is not True and expected in out, out


# PrefetchLocalRead 2/3 and InnerUnroll 2 keep one gate a trip: every next-tile sub-iteration and unroll step reads
# with one token, and the single-buffered refill follows all of the tile's single-buffered reads.
_TWO_WAVE_MIRROR = {"MatrixInstruction": [16, 16, 128, 1, 1, 4, 2, 1, 2], "WorkGroup": [32, 2, 1]}
_DEEP_READ_CASES = [(1, 2, {}, 2, 1), (1, 2, {}, 3, 1), (1, 2, {}, 1, 2),
                    (2, 1, _TWO_WAVE_MIRROR, 2, 1), (2, 1, _TWO_WAVE_MIRROR, 3, 1), (2, 1, _TWO_WAVE_MIRROR, 1, 2)]


@pytest.mark.parametrize("pgrA, pgrB, shape, plr, iu", _DEEP_READ_CASES)
def test_thin_first_keeps_one_gate_a_trip_with_deeper_local_reads(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, shape, plr, iu):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, DepthU=512, PrefetchLocalRead=plr, InnerUnroll=iu,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, **shape)
    assert sol.get("Valid") is True, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    thin = "A" if pgrA < pgrB else "B"
    loop = asm.split("label_LoopBeginL:", 1)[1].split("label_LoopEndL:", 1)[0]
    lines = [line.split("//")[0].strip() for line in loop.splitlines()]
    waits = [line for line in lines if line.startswith("s_wait_tensorcnt")]
    assert waits == ["s_wait_tensorcnt 1"], waits
    refill = [i for i, line in enumerate(lines) if line.startswith("tensor_load_to_lds s[sgprtdm%sGroup0" % thin)]
    assert len(refill) == 1, refill
    gate = next((i for i, line in enumerate(lines) if i > refill[0] and line.startswith("s_wait_tensorcnt")), len(lines))
    late = [line for line in lines[refill[0]:gate] if re.match(r"ds_load\S* v\[vgprValu%s_" % thin, line)]
    assert not late, late


# ---------------------------------------------------------------------------
# The thin-first schedule under a cluster: both tensors may have peers; StinkyTofu places
# one cluster handshake per trip, in front of the single-buffered refill.
# ---------------------------------------------------------------------------
_THIN_FIRST_CLUSTERS = [[2, 1], [4, 1], [1, 2], [1, 4], [2, 2], [2, 4], [4, 2], [4, 4]]


def _thinFirstClusterKernel(pgrA, pgrB, clusterDim, **overrides):
    return _thinFirstKernel(pgrA, pgrB, **dict({"ClusterDim": clusterDim, "Multicast": True,
                                                 "ClusterBarrier": True}, **overrides))


@pytest.mark.parametrize("clusterDim", _THIN_FIRST_CLUSTERS)
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_runs_under_a_cluster(pgrA, pgrB, clusterDim):
    ks = _thinFirstClusterKernel(pgrA, pgrB, clusterDim)
    assert DP.dcpThinFirstUnsupportedReason(ks) is None


@pytest.mark.parametrize("clusterDim", [[2, 1], [1, 2], [2, 4], [4, 4]])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_needs_the_cluster_barrier_under_a_cluster(pgrA, pgrB, clusterDim):
    reason = DP.dcpThinFirstUnsupportedReason(_thinFirstClusterKernel(pgrA, pgrB, clusterDim, ClusterBarrier=False))
    assert reason is not None and "needs ClusterBarrier under ClusterDim=%s" % clusterDim in reason, reason


@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_sets_one_handshake_per_trip_with_a_fixed_lead(pgrA, pgrB):
    options = DP.dcpThinFirstStinkyTofuOptions(_thinFirstClusterKernel(pgrA, pgrB, [2, 4]))
    assert options == {"ReduceClusterBarrierPerLoop": 1, "ClusterBarrierRule3SignalLeadCycles": 200}
    options["ReduceClusterBarrierPerLoop"] = 0
    assert DP.DCP_THIN_FIRST_CLUSTER_OPTIONS["ReduceClusterBarrierPerLoop"] == 1, "the options alias the table"


@pytest.mark.parametrize("pgrA, pgrB, overrides", [
    (1, 2, {"ClusterDim": [1, 1], "Multicast": False, "ClusterBarrier": False}),
    (2, 1, {"ClusterBarrier": False}),
    (2, 2, {}),
    (1, 1, {}),
])
def test_thin_first_options_stay_off_everywhere_else(pgrA, pgrB, overrides):
    assert DP.dcpThinFirstStinkyTofuOptions(_thinFirstClusterKernel(pgrA, pgrB, [2, 4], **overrides)) == {}


def test_auto_pair_ranking_lets_thin_first_give_the_single_buffered_side_peers():
    free = pgrAutoPairRanking(2, _postConversionState(), _F8F4)
    assert len(free) > 1, free
    for clusterDim in ([2, 1], [1, 2], [2, 4], [4, 4]):
        assert pgrAutoPairRanking(2, _postConversionState(ClusterDim=clusterDim), _F8F4) == free


@pytest.mark.parametrize("clusterDim", [[4, 1], [1, 4], [2, 4], [4, 4]])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_solution_runs_thin_first_under_1d_and_2d_clusters(_gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB,
                                                           clusterDim):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, ScheduleIterAlg=4, HalfPLR=0,
                       PrefetchLocalRead=1, InnerUnroll=1, ExpandPointerSwap=False, GlobalSplitU=1, StaggerU=0,
                       ClusterDim=clusterDim, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    assert DP.dcpThinFirst(sol) and sol["Multicast"] and sol["ClusterBarrier"]
    assert DP.dcpThinFirstStinkyTofuOptions(sol) == DP.DCP_THIN_FIRST_CLUSTER_OPTIONS
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    _assertOneHandshakeLeadsTheThinRefill(asm, "A" if pgrA < pgrB else "B")


# Under a cluster the init-C copy of the first sub-iteration rejoins the loop at sub-iteration 1, so the
# single-buffered refill (sub-iteration LoopIters - PrefetchLocalRead - 1) has to be the first one, or the kernel
# drops the copy with InitCIterWmma 0.
@pytest.mark.parametrize("overrides, clause", [
    ({"DepthU": 256}, None),
    ({"DepthU": 512}, "needs InitCIterWmma=0 or PrefetchLocalRead=3 under ClusterDim [2, 4]: the single-buffered "
                      "refill sits in sub-iteration 2"),
    ({"DepthU": 512, "InitCIterWmma": 0}, None),
    ({"DepthU": 512, "PrefetchLocalRead": 3}, None),
    ({"DepthU": 512, "PrefetchLocalRead": 2}, "needs InitCIterWmma=0 or PrefetchLocalRead=3"),
    ({"DepthU": 512, "PrefetchLocalRead": 2, "InitCIterWmma": 0}, None),
    ({"DepthU": 512, "InnerUnroll": 2}, None),
    ({"DepthU": 1024, "InnerUnroll": 2}, "needs InitCIterWmma=0 or PrefetchLocalRead=3"),
])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_refills_in_the_init_c_copy_under_a_cluster(pgrA, pgrB, overrides, clause):
    ks = _thinFirstClusterKernel(pgrA, pgrB, [2, 4], **dict({"MatrixInstK": 128, "InitCIterWmma": 1}, **overrides))
    reason = DP.dcpThinFirstUnsupportedReason(ks)
    assert reason is None if clause is None else (reason is not None and clause in reason), reason


@pytest.mark.parametrize("clusterDim", [[2, 1], [4, 1], [1, 2], [1, 4], [2, 4], [4, 4]])
@pytest.mark.parametrize("plr, iu, initC", [(2, 1, 0), (3, 1, -1), (1, 2, -1)])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_with_deeper_local_reads_handshakes_at_the_thin_refill_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, plr, iu, initC, clusterDim):
    shape = {} if pgrA < pgrB else _TWO_WAVE_MIRROR
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, DepthU=512, PrefetchLocalRead=plr, InnerUnroll=iu,
                       InitCIterWmma=initC, ClusterDim=clusterDim, PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB, **shape)
    assert sol.get("Valid") is True and sol["ClusterBarrier"], out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    _assertOneHandshakeLeadsTheThinRefill(asm, "A" if pgrA < pgrB else "B")


@pytest.mark.parametrize("pgrA, pgrB, clusterDim", [(1, 2, [2, 1]), (2, 1, [1, 2])])
def test_thin_first_rejects_a_late_refill_with_the_init_c_copy_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim):
    shape = {} if pgrA < pgrB else _TWO_WAVE_MIRROR
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, DepthU=512, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, **shape)
    assert sol.get("Valid") is not True
    assert "needs InitCIterWmma=0 or PrefetchLocalRead=3 under ClusterDim %s" % clusterDim in out, out


@pytest.mark.parametrize("scheduleIterAlg", [0, 3])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_solution_rejects_a_divergent_pair_off_schedule_iter_alg_4(_gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                  pgrA, pgrB, scheduleIterAlg):
    sol, out = _derive(gfx1250_iim, assembler, capsys, ScheduleIterAlg=scheduleIterAlg,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is False, out
    assert "needs ScheduleIterAlg=4, whose StinkyTofu backend derives every gate of the thin-first schedule" in out, out


@pytest.mark.parametrize("overrides", [{"GlobalSplitU": 3}, {"StaggerU": 32}, {"GlobalSplitU": 3, "StaggerU": 32}])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_thin_first_runs_with_a_k_split_and_a_stagger(_gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB,
                                                       overrides):
    assert DP.dcpThinFirstUnsupportedReason(_thinFirstKernel(pgrA, pgrB, **overrides)) is None
    sol, out = _derive(gfx1250_iim, assembler, capsys, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, **overrides)
    assert sol.get("Valid") is True, out
    assert DP.dcpThinFirst(sol)
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs



def _thickFillZeroesAndRebaseReads(asm):
    """SGPRs the thick fill past the end of K zeroes, and the SGPRs removeStagger multiplies by."""
    sets, zeroed, reads = {}, set(), set()

    def num(name, off):
        value = sets.get(name)
        while value is not None and not value.isdigit():
            alias = re.fullmatch(r"(sgpr\w+)(?:\+(\d+))?", value)
            if not alias:
                return None
            off += int(alias.group(2) or 0)
            value = sets.get(alias.group(1))
        return None if value is None else int(value) + off

    for line in asm.splitlines():
        m = re.match(r"\s*\.set\s+(sgpr\w+),\s*(\S+)", line)
        if m:
            sets[m.group(1)] = m.group(2)
            continue
        code = line.split("//")[0]
        m = re.match(r"\s*s_cmov_b32 s\[(sgpr\w+)(?:\+(\d+))?\], 0\s*$", code)
        if m and "no further thick advance" in line:
            zeroed.add(num(m.group(1), int(m.group(2) or 0)))
        elif "start offset S in bytes" in line:
            reads |= {num(n, int(o or 0)) for n, o in re.findall(r"s\[(sgpr\w+)(?:\+(\d+))?\]", code)}
    return zeroed - {None}, reads - {None}


_TWO_WAVES = {"MatrixInstruction": [16, 16, 128, 1, 1, 2, 4, 2, 1], "WorkGroup": [32, 2, 1]}


@pytest.mark.parametrize("pgrA, pgrB, overrides", [
    # The double-buffered set advances by the tensor's own GlobalReadIncs.
    pytest.param(1, 2, {"TDMFuse": 1, "ProblemType": _UNSCALED}, id="no-scales-A-single"),
    pytest.param(2, 1, {"TDMFuse": 1, "ProblemType": _UNSCALED}, id="no-scales-B-single"),
    pytest.param(1, 2, {"TDMFuse": 1, "ProblemType": {"MXBlockB": 0}}, id="scale-on-A-only"),
    pytest.param(2, 1, {"TDMFuse": 1, "ProblemType": {"MXBlockA": 0}}, id="scale-on-B-only"),
    pytest.param(1, 2, {"TDMFuse": 2}, id="riding-scales-A-single"),
    pytest.param(2, 1, {"TDMFuse": 3}, id="riding-scales-B-single"),
    pytest.param(1, 2, dict(_TWO_WAVES, TDMFuse=2), id="two-wave-stash-A-single"),
    pytest.param(2, 1, dict(_TWO_WAVES, TDMFuse=3), id="two-wave-stash-B-single"),
    # It advances by a per-set increment: the paired sets, and the scales riding the double-buffered set.
    pytest.param(1, 2, {"TDMFuse": 1}, id="paired-sets"),
    pytest.param(1, 2, {"TDMFuse": 3}, id="riding-scales-double-buffered"),
])
def test_thin_first_rebases_the_k_tail_from_an_increment_the_thick_fill_keeps(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, overrides):
    """The fill past the end of K zeroes the double-buffered set's increment; removeStagger must not read it."""
    sol, out = _derive(gfx1250_iim, assembler, capsys, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB,
                       StaggerU=32, ClusterDim=[1, 1], **overrides)
    assert sol.get("Valid") is True and DP.dcpThinFirst(sol), out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs
    zeroed, reads = _thickFillZeroesAndRebaseReads(asm)
    assert zeroed and reads, "needs both the thick fill past the end of K and the stagger removal"
    assert not zeroed & reads, "removeStagger rebases the K tail by an increment the thick fill zeroed"

# ---------------------------------------------------------------------------
# Divergent configurations the thin-first schedule does not cover yet, by test (a whole function or one
# parameter set). Strict: a test that passes once its class lands fails until its entry goes.
# ---------------------------------------------------------------------------
_PENDING_CLASS = {
}


@pytest.fixture(autouse=True)
def _pending_divergent_class(request):
    why = _PENDING_CLASS.get(request.node.name) or _PENDING_CLASS.get(getattr(request.node, "originalname", ""))
    if why:
        request.applymarker(pytest.mark.xfail(
            reason="divergent pair rejected until the thin-first schedule covers " + why, strict=True))
