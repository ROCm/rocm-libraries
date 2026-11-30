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
    DCP_DSCNT_DRAIN_RE,
    DCP_MAX_LDS_BLOCKS_DIVERGENT,
    DCP_THICK_GATE_SUPPORTED,
    DCP_THICK_GATE_TEXT,
    DCP_THICK_GATE_TOKENS,
    dcpClusterHandshakeViolations,
    dcpClusterRejectReason,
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
        "ScheduleIterAlg": 0,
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
        ({"ScheduleIterAlg": 3}, "ScheduleIterAlg=0"),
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


@pytest.mark.parametrize("scheduleIterAlg, accepted", [(0, True), (1, False), (2, False), (3, False), (4, True)])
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
        "TDMFuse": 0,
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
@pytest.mark.parametrize("tdmFuse", [0, 1])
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


# ---------------------------------------------------------------------------
# Text-gate count = descriptor sets one fill issues (1 scale-less, 2 with MX).
# ---------------------------------------------------------------------------
_SCALE_LESS_PROBLEM = {"MacDataTypeA": "B", "MacDataTypeB": "B", "DataType": "B",
                       "DestDataType": "B", "ComputeDataType": "s",
                       "MXBlockA": 0, "MXBlockB": 0}


def _scaleLessDivergent(pgrA, pgrB):
    return dict(ProblemType=dict(_SCALE_LESS_PROBLEM),
                MatrixInstruction=[16, 16, 32, 1, 1, 2, 2, 2, 2],
                DepthU=256, MaxLDS=327680, LDSTrInst=False, TDMFuse=0,
                PrefetchGlobalRead=max(pgrA, pgrB),
                PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)


def _thickGates(asm, thick):
    """First s_wait_tensorcnt anywhere below each thick fill label, as production reads it."""
    lines = asm.splitlines(keepends=True)
    gates = []
    for i, line in enumerate(lines):
        if ("DcpEarlyFill%s" % thick) not in line or not line.rstrip().endswith(":"):
            continue
        gates.append(next((int(m.group(1)) for m in
                           (DP.DCP_TENSORCNT_RE.match(c) for c in lines[i + 1:]) if m),
                          None))
    return gates


@pytest.mark.parametrize("initCIterWmma", [0, 1])
@pytest.mark.parametrize("pgrA, pgrB, thick", [(1, 2, "B"), (2, 1, "A")])
def test_scale_less_divergent_pair_gates_on_its_single_fill(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, thick, initCIterWmma):
    sol, out = _derive(gfx1250_iim, assembler, capsys, InitCIterWmma=initCIterWmma,
                       **_scaleLessDivergent(pgrA, pgrB))
    assert sol.get("Valid") is True, out
    gate = decoupledThickGateRelaxation(sol)
    assert (gate.mechanism, gate.tensorcnt) == (DCP_THICK_GATE_TEXT, 1)

    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm
    prologue = asm.split("s_wait_tensorcnt", 1)[0]
    assert prologue.count("tensor_load_to_lds") == 1, (
        "the pre-loop fill issues %d tensor ops, so 1 is the wrong allowance"
        % prologue.count("tensor_load_to_lds"))
    gates = _thickGates(asm, thick)
    assert gates and set(gates) == {1}, gates
    assert "s_wait_tensorcnt 2" not in asm


@pytest.mark.parametrize("initCIterWmma", [0, 1])
@pytest.mark.parametrize("pgrA, pgrB, thick", [(1, 2, "B"), (2, 1, "A")])
def test_mx_divergent_pair_still_gates_on_two(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, thick, initCIterWmma):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=0,
                       PrefetchGlobalRead=2, InitCIterWmma=initCIterWmma,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    gate = decoupledThickGateRelaxation(sol)
    assert (gate.mechanism, gate.tensorcnt) == (DCP_THICK_GATE_TEXT, 2)

    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm
    prologue = asm.split("s_wait_tensorcnt", 1)[0]
    assert prologue.count("tensor_load_to_lds") == 2
    gates = _thickGates(asm, thick)
    assert gates and set(gates) == {2}, gates


def test_solution_rejects_a_plr_that_leaves_no_late_sub_iteration(
        _gp_gfx1250, gfx1250_iim, assembler, capsys):
    """KernelWriter asserts numItersPLR unconditionally; ClusterLocalRead must not skip this reject."""
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=0, DepthU=128,
                       ClusterLocalRead=0, PrefetchGlobalRead=2,
                       PrefetchGlobalReadA=1, PrefetchGlobalReadB=2)
    assert sol.get("Valid") is False, out
    assert "is a multiple of LoopIters=1" in out, out


@pytest.mark.parametrize(
    "overrides, clause",
    [
        ({"ClusterDim": [1, 2]}, "the single-buffered A cannot have cluster peers"),
        ({"ClusterDim": [2, 2]}, "the single-buffered A cannot have cluster peers"),
        ({"PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 1, "ClusterDim": [2, 1]},
         "the single-buffered B cannot have cluster peers"),
        ({"ProblemType": {"Sparse": 1}}, "Sparse is not supported"),
        ({"1LDSBuffer": 1}, "1LDSBuffer=1 allows one LDS block per tensor"),
        ({"PrefetchGlobalRead": 1, "PrefetchGlobalReadA": 0, "PrefetchGlobalReadB": 1},
         "leave both tensors on one LDS block"),
        ({"PrefetchGlobalRead": 1, "PrefetchGlobalReadA": 1, "PrefetchGlobalReadB": 0},
         "leave both tensors on one LDS block"),
        ({"ScheduleIterAlg": 3},
         "leaves no complete fill group to re-slot"),
        ({"TDMFuse": 0, "ScheduleIterAlg": 0},
         "relaxes the thick tensor's gate in the emitted text, which needs _StinkyTofuOptLevel=3; "
         "ScheduleIterAlg=0 derives 0"),
        ({"TDMFuse": 0, "ScheduleIterAlg": 0, "ClusterDim": [2, 1]},
         "relaxes the thick tensor's gate in the emitted text, which needs _StinkyTofuOptLevel=3; "
         "ScheduleIterAlg=0 derives 0"),
        ({"TDMFuse": 0, "ScheduleIterAlg": 0, "PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 1, "ClusterDim": [1, 2]},
         "relaxes the thick tensor's gate in the emitted text, which needs _StinkyTofuOptLevel=3; "
         "ScheduleIterAlg=0 derives 0"),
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
_HANDSHAKE_ARMS = [(0, 4), (1, 0), (1, 4), (2, 0), (2, 4), (3, 0), (3, 4)]
# MXSA is live here, so A single-buffered at TDMFuse 3 is rejected under a cluster.
_THICK_AXIS_CASES = [c + arm for c in _THICK_AXIS_CLUSTERS for arm in _HANDSHAKE_ARMS
                     if not (c[0] < c[1] and arm[0] == 3)]


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse, scheduleIterAlg", _THICK_AXIS_CASES)
def test_solution_lets_the_double_buffered_tensor_multicast(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse,
        scheduleIterAlg):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse,
                       ScheduleIterAlg=scheduleIterAlg, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    assert sol["Multicast"] and sol["ClusterBarrier"]
    assert sol["InternalSupportParams"]["SupportUserGSU"] is True


_MX_BOTH = {"MXBlockA": 32, "MXBlockB": 32}


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, override, expected", [
    (1, 2, [2, 1], {}, None),
    (1, 2, [1, 2], {}, "single-buffered A"),
    (2, 1, [1, 4], {}, None),
    (2, 1, [4, 1], {}, "single-buffered B"),
    (2, 1, [2, 2], {}, "single-buffered B"),
    (2, 2, [2, 2], {}, None),
    (1, 2, [1, 1], {}, None),
    (1, 2, [2, 1], {"ClusterBarrier": False}, "double-buffered B needs ClusterBarrier"),
    (2, 1, [1, 2], {"ClusterBarrier": False}, "double-buffered A needs ClusterBarrier"),
    (1, 2, [2, 1], {"Multicast": False, "ClusterBarrier": False}, None),
    (1, 2, [2, 1], {"HalfPLR": 1, "InitCIterWmma": 0, "TDMFuse": 1}, "HalfPLR=1 with InitCIterWmma=0 at TDMFuse=1"),
    (2, 1, [1, 2], {"HalfPLR": 2, "InitCIterWmma": 0, "TDMFuse": 1}, "HalfPLR=2 with InitCIterWmma=0 at TDMFuse=1"),
    (1, 2, [4, 1], {"HalfPLR": 3, "InitCIterWmma": 0, "TDMFuse": 1}, "HalfPLR=3 with InitCIterWmma=0 at TDMFuse=1"),
    (1, 2, [2, 1], {"HalfPLR": 3, "InitCIterWmma": 0, "TDMFuse": 0}, None),
    (2, 1, [1, 4], {"HalfPLR": 1, "InitCIterWmma": 0, "TDMFuse": 0}, None),
    (1, 2, [4, 1], {"HalfPLR": 1, "InitCIterWmma": 0, "TDMFuse": 2}, "HalfPLR=1 with InitCIterWmma=0 at TDMFuse=2"),
    (2, 1, [1, 4], {"HalfPLR": 2, "InitCIterWmma": 0, "TDMFuse": 3}, "HalfPLR=2 with InitCIterWmma=0 at TDMFuse=3"),
    (2, 1, [1, 2], {"HalfPLR": 2, "InitCIterWmma": 1, "TDMFuse": 3}, None),
    (2, 1, [1, 2], {"HalfPLR": 3, "InitCIterWmma": 1, "TDMFuse": 3}, "HalfPLR=3 halves the double-buffered A"),
    (1, 2, [2, 1], {"TDMFuse": 3, "ProblemType": _MX_BOTH}, "at TDMFuse=3 MXSA rides the double-buffered B's descriptor set"),
    (1, 2, [2, 1], {"TDMFuse": 3}, None),
    (2, 1, [1, 2], {"TDMFuse": 2, "ProblemType": _MX_BOTH}, None),
    (2, 1, [1, 2], {"TDMFuse": 2, "NumWaves": 2, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH},
     "on 2 waves at TDMFuse=2 with MX scales on both tensors"),
    (2, 1, [1, 4], {"TDMFuse": 3, "NumWaves": 2, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH},
     "on 2 waves at TDMFuse=3 with MX scales on both tensors"),
    (2, 1, [1, 2], {"TDMFuse": 2, "NumWaves": 2, "ScheduleIterAlg": 0, "ProblemType": _MX_BOTH}, None),
    (2, 1, [1, 2], {"TDMFuse": 2, "NumWaves": 4, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH}, None),
    (1, 2, [2, 1], {"TDMFuse": 2, "NumWaves": 2, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH}, None),
    (2, 1, [1, 2], {"TDMFuse": 2, "NumWaves": 2, "ScheduleIterAlg": 4}, None),
    (2, 1, [1, 2], {"TDMFuse": 1, "NumWaves": 2, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH}, None),
    (2, 1, [1, 4], {"TDMFuse": 0, "NumWaves": 2, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH}, None),
    (1, 2, [2, 1], {"TDMFuse": 1, "NumWaves": 2, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH}, None),
    (1, 2, [4, 1], {"TDMFuse": 0, "NumWaves": 2, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH}, None),
    (1, 2, [2, 1], {"TDMFuse": 2}, None),
    (2, 1, [1, 4], {"TDMFuse": 2}, None),
    (2, 1, [1, 2], {"TDMFuse": 3}, None),
    (1, 2, [2, 1], {"HalfPLR": 3, "InitCIterWmma": 1, "TDMFuse": 0}, None),
    (2, 1, [1, 4], {"HalfPLR": 3, "InitCIterWmma": 1, "TDMFuse": 0}, None),
    (1, 2, [2, 1], {"HalfPLR": 1, "InitCIterWmma": 1, "TDMFuse": 1}, None),
    (2, 1, [1, 2], {"HalfPLR": 2, "InitCIterWmma": 1, "TDMFuse": 1}, None),
    (1, 2, [2, 1], {"HalfPLR": 2, "InitCIterWmma": 1, "TDMFuse": 1}, "HalfPLR=2 halves the double-buffered B"),
    (2, 1, [1, 2], {"HalfPLR": 1, "InitCIterWmma": 1, "TDMFuse": 1}, "HalfPLR=1 halves the double-buffered A"),
    (2, 1, [1, 4], {"HalfPLR": 3, "InitCIterWmma": 1, "TDMFuse": 1}, "HalfPLR=3 halves the double-buffered A"),
    (1, 2, [1, 1], {"HalfPLR": 3}, None),
    # Mirrors, so every arm above is pinned for both single-buffered sides.
    (1, 2, [2, 2], {}, "single-buffered A"),
    (1, 2, [4, 1], {}, None),
    (2, 1, [1, 1], {}, None),
    (2, 1, [1, 1], {"HalfPLR": 3}, None),
    (2, 1, [1, 2], {"Multicast": False, "ClusterBarrier": False}, None),
    (2, 1, [1, 2], {"HalfPLR": 3, "InitCIterWmma": 0, "TDMFuse": 1}, "HalfPLR=3 with InitCIterWmma=0 at TDMFuse=1"),
    (2, 1, [1, 4], {"HalfPLR": 2, "InitCIterWmma": 0, "TDMFuse": 2}, "HalfPLR=2 with InitCIterWmma=0 at TDMFuse=2"),
    (1, 2, [4, 1], {"HalfPLR": 1, "InitCIterWmma": 0, "TDMFuse": 3}, "HalfPLR=1 with InitCIterWmma=0 at TDMFuse=3"),
    (1, 2, [4, 1], {"HalfPLR": 2, "InitCIterWmma": 0, "TDMFuse": 0}, None),
    (2, 1, [1, 2], {"HalfPLR": 3, "InitCIterWmma": 0, "TDMFuse": 0}, None),
    (1, 2, [2, 1], {"HalfPLR": 1, "InitCIterWmma": 1, "TDMFuse": 3}, None),
    (1, 2, [2, 1], {"HalfPLR": 3, "InitCIterWmma": 1, "TDMFuse": 3}, "HalfPLR=3 halves the double-buffered B"),
    (1, 2, [2, 1], {"HalfPLR": 3, "InitCIterWmma": 1, "TDMFuse": 1}, "HalfPLR=3 halves the double-buffered B"),
    (1, 2, [2, 1], {"TDMFuse": 2, "ProblemType": _MX_BOTH}, None),
    (2, 1, [1, 2], {"TDMFuse": 3, "ProblemType": _MX_BOTH}, None),
    # Whole messages, remedy included, of the 2-wave ScheduleIterAlg=4 arm and the wave-split loop arm.
    (2, 1, [1, 2], {"TDMFuse": 3, "NumWaves": 2, "ScheduleIterAlg": 4, "ProblemType": _MX_BOTH},
     "on 2 waves at TDMFuse=3 with MX scales on both tensors, ScheduleIterAlg=4 issues an LDS read between the late "
     "fill's read drain and its barrier, so wave 0 would signal with the iteration's LDS reads in flight; set "
     "ScheduleIterAlg=0, use 4 waves, or ClusterDim=[1,1]"),
    (1, 2, [4, 1], {"HalfPLR": 2, "InitCIterWmma": 0, "TDMFuse": 3},
     "HalfPLR=2 with InitCIterWmma=0 at TDMFuse=3 turns on the wave-split cluster-barrier loop, which the handshake "
     "does not cover; set InitCIterWmma=1, TDMFuse=0 or ClusterDim=[1,1]"),
])
def test_cluster_reject_reason(pgrA, pgrB, clusterDim, override, expected):
    ks = dict({"PrefetchGlobalRead": 1, "PrefetchGlobalReadA": pgrA, "PrefetchGlobalReadB": pgrB,
               "ClusterDim": clusterDim, "Multicast": True, "ClusterBarrier": True}, **override)
    reason = dcpClusterRejectReason(ks)
    assert (reason is None) if expected is None else (expected in reason), reason


_HANDSHAKE_ASM = {}


# (PrefetchGlobalReadA, PrefetchGlobalReadB, ClusterDim, single-buffered side)
_HANDSHAKE_PAIRS = [(1, 2, [2, 1], "A"), (2, 1, [1, 2], "B")]
_HANDSHAKE_CASES = [pair + arm for pair in _HANDSHAKE_PAIRS for arm in _HANDSHAKE_ARMS
                    if not (pair[3] == "A" and arm[0] == 3)]


def _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse, scheduleIterAlg,
                  **overrides):
    """Emitted text of a handshake pair, shared across the tests below."""
    key = (pgrA, pgrB, tuple(clusterDim), tdmFuse, scheduleIterAlg, tuple(sorted(overrides.items())))
    if key not in _HANDSHAKE_ASM:
        sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse,
                           ScheduleIterAlg=scheduleIterAlg, ClusterDim=clusterDim,
                           PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, **overrides)
        assert sol.get("Valid") is True, out
        errs, asm = _emitDerived(sol, assembler)
        assert errs == [0] and asm, (errs, capsys.readouterr().out[-2000:])
        _HANDSHAKE_ASM[key] = asm
    return _HANDSHAKE_ASM[key]


def _handshakeLines(asm):
    """(lines, code without comments, elected cluster signal, the cluster wait after it)."""
    lines = asm.splitlines()
    code = [line.split("//")[0].strip() for line in lines]
    sig = next(i for i, line in enumerate(code)
               if line == "s_barrier_signal -3" and i > 0 and "DcpCSigSkip" in code[i - 1])
    wait = code.index("s_barrier_wait -3", sig + 1)
    return lines, code, sig, wait


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse, scheduleIterAlg", _HANDSHAKE_CASES)
def test_emitted_handshake_signals_after_the_read_barrier_and_waits_after_the_refill(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse,
        scheduleIterAlg):
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse,
                        scheduleIterAlg)
    thinSet = _thinSet(thin, tdmFuse)
    assert dcpClusterHandshakeViolations(asm, thin, thinSet) == []
    _, lines, sig, wait = _handshakeLines(asm)
    late = [line for line in lines[sig:wait] if line.startswith("tensor_load_to_lds")]
    # Wave-separated TDM uses one descriptor name for both tensors, so a load inside the
    # single-buffered late-fill branch is not classified by name.
    assert late and (tdmFuse == 0 or all(any("tdm%sGroup0" % tc in line for tc in thinSet)
                                         for line in late)), late
    assert not any(line.startswith("s_wait_tensorcnt") for line in lines[sig - 3:wait + 1]), \
        lines[sig - 3:wait + 1]


def _mutate(asm, edit):
    lines, _, sig, wait = _handshakeLines(asm)
    edit(lines, sig, wait)
    return "\n".join(lines)


def _dropSignal(lines, sig, wait):
    del lines[sig]


def _signalTwice(lines, sig, wait):
    lines[sig + 1:sig + 1] = [lines[sig - 2], lines[sig - 1].replace("DcpCSigSkip", "DcpCSigSkipX"),
                              lines[sig], "label_DcpCSigSkipX:"]


def _readAfterTheBarrier(lines, sig, wait):
    lines.insert(sig - 2, "ds_load_b32 v0, v0")


def _signalAheadOfTheBarrier(lines, sig, wait):
    barrier = [i for i in range(sig) if lines[i].lstrip().startswith("s_barrier_wait -1")][-1]
    pair = lines[barrier - 1:barrier + 1]
    del lines[barrier - 1:barrier + 1]
    lines[sig:sig] = pair


def _loadAfterTheWait(lines, sig, wait):
    load = next(i for i in range(sig, wait) if lines[i].lstrip().startswith("tensor_load_to_lds"))
    lines.insert(wait + 1, lines[load])


def _waitOnOneWave(lines, sig, wait):
    lines[wait:wait + 1] = ["s_cmp_eq_u32 s[sgprWaveIdx], 1", "s_cbranch_scc0 label_DcpWaitSkip",
                            lines[wait], "label_DcpWaitSkip:"]


def _dropHandshake(lines, sig, wait):
    del lines[wait]
    del lines[sig - 2:sig + 2]


def _dropWait(lines, sig, wait):
    del lines[wait]


def _isLoad(line):
    return line.lstrip().startswith("tensor_load_to_lds")


def _thickLoadInTheWindow(lines, sig, wait):
    drain = [i for i in range(sig) if lines[i].lstrip().startswith("s_wait_dscnt")][-1]
    lines.insert(wait, next(filter(_isLoad, reversed(lines[:drain]))))


def _bypassTheHandshake(lines, sig, wait):
    drain = [i for i in range(sig) if lines[i].lstrip().startswith("s_wait_dscnt")][-1]
    lines.insert(wait + 1, "label_DcpBypass:")
    lines.insert(drain, "s_cbranch_vccz label_DcpBypass")


def _joinInTheElection(lines, sig, wait):
    lines.insert(sig - 1, "label_DcpJoin:")


def _loadAheadOfTheBarrier(lines, sig, wait):
    barrier = [i for i in range(sig) if lines[i].lstrip().startswith("s_barrier_signal -1")][-1]
    lines.insert(barrier, next(filter(_isLoad, lines[sig:wait])))


def _readInTheElectionSlot(lines, sig, wait):
    lines.insert(sig - 1, "ds_read_b32 v0, v0")


def _waitOnWaveZeroPastANop(lines, sig, wait):
    lines[wait:wait + 1] = ["s_cmp_eq_u32 s[sgprWaveIdx], 0", "s_nop 0",
                            "s_cbranch_scc0 label_DcpWaitSkip", lines[wait], "label_DcpWaitSkip:"]


def _waitOnARegisterCompare(lines, sig, wait):
    lines[wait:wait + 1] = ["s_cmp_eq_u32 s[sgprWaveIdx], s54", "s_cbranch_scc0 label_DcpWaitSkip",
                            lines[wait], "label_DcpWaitSkip:"]


def _closeTheLoopWithALongJump(lines, sig, wait):
    back = next(i for i in range(wait, len(lines))
                if lines[i].split("//")[0].split() == ["s_cbranch_scc0", "label_LoopBeginL"])
    lines[back:back + 1] = ["s_cbranch_scc1 label_DcpLoopExit", "s_getpc_b64 s[90:91]",
                            "s_add_i32 s92, label_LoopBeginL, 4", "s_add_u32 s90, s90, s92",
                            "s_addc_u32 s91, s91, 0", "s_setpc_b64 s[90:91]", "label_DcpLoopExit:"]


def _bypassALongJumpLoop(lines, sig, wait):
    _closeTheLoopWithALongJump(lines, sig, wait)
    _bypassTheHandshake(lines, sig, wait)


def _longJumpAheadOfTheElection(lines, sig, wait):
    drain = max(i for i in range(sig) if DCP_DSCNT_DRAIN_RE.match(lines[i]))
    lines[sig - 2:sig - 2] = ["s_getpc_b64 s[90:91]", "s_add_i32 s92, label_DcpDrainAgain, 4",
                              "s_add_u32 s90, s90, s92", "s_addc_u32 s91, s91, 0", "s_setpc_b64 s[90:91]"]
    lines.insert(drain, "label_DcpDrainAgain:")


def _indirectJumpAtTheLoopHead(lines, sig, wait):
    lines.insert([line.split("//")[0].strip() for line in lines].index("label_LoopBeginL:") + 1,
                 "s_swappc_b64 s[90:91], s[92:93]")


def _skipBackToTheDrain(lines, sig, wait):
    skip = lines[sig - 1].split("//")[0].split()[1]
    del lines[next(i for i in range(sig + 1, len(lines)) if lines[i].split("//")[0].strip() == skip + ":")]
    drain = max(i for i in range(sig) if DCP_DSCNT_DRAIN_RE.match(lines[i]))
    lines.insert(drain, skip + ":")


def _sendTheOtherWavesBackAfterTheWait(lines, sig, wait):
    lines[wait + 1:wait + 1] = ["s_cmp_eq_u32 s[sgprWaveIdx], 0", "s_cbranch_scc0 label_LoopBeginL"]


def _sendTheOtherWavesToAnUnknownLabel(lines, sig, wait):
    lines[wait + 1:wait + 1] = ["s_cmp_eq_u32 s[sgprWaveIdx], 0", "s_cbranch_scc0 label_DcpNowhere"]


def _signalAheadOfTheEnd(lines, sig, wait):
    lines.insert(max(i for i, line in enumerate(lines) if line.lstrip().startswith("s_endpgm")), "s_barrier_signal -3")


def _signalInsteadOfTheEnd(lines, sig, wait):
    lines[max(i for i, line in enumerate(lines) if line.lstrip().startswith("s_endpgm"))] = "s_barrier_signal -3"


def _skipTheHandshakeOn(ahead, branch, lines, sig, wait):
    """`ahead` and an SCC branch in front of the main loop that land past its back-edge."""
    code = [line.split("//")[0].strip() for line in lines]
    head = code.index("label_LoopBeginL:")
    back = next(i for i in range(wait, len(lines)) if code[i].split() == ["s_cbranch_scc0", "label_LoopBeginL"])
    lines.insert(back + 1, "label_DcpWaveSkip:")
    lines[head:head] = ahead + [branch + " label_DcpWaveSkip"]


def _otherWavesSkipOnAGreaterThanCompare(lines, sig, wait):
    _skipTheHandshakeOn(["s_cmp_gt_u32 s[sgprWaveIdx], 0"], "s_cbranch_scc1", lines, sig, wait)


def _otherWavesSkipOnAReversedCompare(lines, sig, wait):
    _skipTheHandshakeOn(["s_cmp_lt_u32 0, s[sgprWaveIdx]"], "s_cbranch_scc1", lines, sig, wait)


def _otherWavesSkipOnASignedCompare(lines, sig, wait):
    _skipTheHandshakeOn(["s_cmp_lt_i32 s[sgprWaveIdx], 1"], "s_cbranch_scc0", lines, sig, wait)


def _otherWavesSkipOnACmpkCompare(lines, sig, wait):
    _skipTheHandshakeOn(["s_cmpk_gt_u32 s[sgprWaveIdx], 0"], "s_cbranch_scc1", lines, sig, wait)


def _oddWavesSkipOnAWaveIndexAnd(lines, sig, wait):
    _skipTheHandshakeOn(["s_and_b32 s54, s[sgprWaveIdx], 1"], "s_cbranch_scc1", lines, sig, wait)


def _waveZeroGoesBackOnAGreaterThanCompare(lines, sig, wait):
    lines[wait + 1:wait + 1] = ["s_cmp_gt_u32 s[sgprWaveIdx], 0", "s_cbranch_scc0 label_LoopBeginL"]


_BROKEN_HANDSHAKES = [
    (_dropSignal, "waits with no signal posted"),
    (_signalTwice, "signals twice"),
    (_readAfterTheBarrier, "ds_load_b32 before its read barrier"),
    (_signalAheadOfTheBarrier, "before its read barrier"),
    (_loadAfterTheWait, "issues a tensor load after its cluster wait"),
    (_waitOnOneWave, "depends on the wave index"),
    (_dropHandshake, "holds 0 cluster handshakes"),
    (_dropHandshake, "no decoupled-PGR cluster signal"),
    (_signalAheadOfTheEnd, "ends with a signal posted"),
    (_signalInsteadOfTheEnd, "a cluster signal is still posted at the end"),
    (_dropWait, "has no cluster wait after its signal"),
    (_thickLoadInTheWindow, "a double-buffered tensor load precedes its cluster wait"),
    (_bypassTheHandshake, "skips its cluster signal"),
    (_bypassALongJumpLoop, "skips its cluster signal"),
    (_longJumpAheadOfTheElection, "s_setpc_b64 before its read barrier"),
    (_joinInTheElection, "lands inside its election"),
    (_loadAheadOfTheBarrier, "tensor_load_to_lds before its read barrier"),
    (_readInTheElectionSlot, "ds_read_b32 sits in the election slot"),
    (_waitOnWaveZeroPastANop, "depends on the wave index"),
    (_waitOnARegisterCompare, "signals twice"),
    (_indirectJumpAtTheLoopHead, "jumps to an unknown label"),
    (_skipBackToTheDrain, "goes back over or into a cluster barrier region"),
    (_sendTheOtherWavesBackAfterTheWait, "goes back over or into a cluster barrier region"),
    (_sendTheOtherWavesToAnUnknownLabel, "jumps to an unknown label"),
    (_otherWavesSkipOnAGreaterThanCompare, "depends on the wave index"),
    (_otherWavesSkipOnAReversedCompare, "depends on the wave index"),
    (_otherWavesSkipOnASignedCompare, "depends on the wave index"),
    (_otherWavesSkipOnACmpkCompare, "depends on the wave index"),
    (_oddWavesSkipOnAWaveIndexAnd, "depends on the wave index"),
    (_waveZeroGoesBackOnAGreaterThanCompare, "goes back over or into a cluster barrier region"),
]


@pytest.mark.parametrize("edit, expected", _BROKEN_HANDSHAKES)
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse, scheduleIterAlg", _HANDSHAKE_CASES)
def test_handshake_checker_flags_each_broken_shape(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse,
        scheduleIterAlg, edit, expected):
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse,
                        scheduleIterAlg)
    problems = dcpClusterHandshakeViolations(_mutate(asm, edit), thin, _thinSet(thin, tdmFuse))
    assert any(expected in problem for problem in problems), problems


# A wave-index guard that skips no cluster barrier stays accepted.
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse, scheduleIterAlg", _HANDSHAKE_CASES)
def test_handshake_checker_accepts_a_short_wave_index_guard(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse, scheduleIterAlg):
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse, scheduleIterAlg)

    def guard(lines, sig, wait):
        drain = max(i for i in range(sig) if DCP_DSCNT_DRAIN_RE.match(lines[i]))
        lines[drain:drain] = ["s_cmp_ge_u32 s[sgprWaveIdx], 2", "s_cbranch_scc1 label_DcpShortGuard", "s_nop 0",
                              "label_DcpShortGuard:"]

    assert dcpClusterHandshakeViolations(_mutate(asm, guard), thin, _thinSet(thin, tdmFuse)) == []


# A branch keeps the classification of the SCC write it reads across instructions that do not write SCC: a uniform
# skip past a read of the wave index stays accepted, and a wave-index skip past one stays rejected.
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse, scheduleIterAlg", _HANDSHAKE_CASES)
def test_handshake_checker_keeps_an_scc_classification_across_a_non_writer(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse, scheduleIterAlg):
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse, scheduleIterAlg)

    def problems(compare):
        mutated = _mutate(asm, lambda lines, sig, wait: _skipTheHandshakeOn(
            [compare, "s_mul_i32 s54, s[sgprWaveIdx], 4"], "s_cbranch_scc1", lines, sig, wait))
        return dcpClusterHandshakeViolations(mutated, thin, _thinSet(thin, tdmFuse))

    assert problems("s_cmp_eq_u32 s[sgprLoopCounterL], 0") == []
    wave = problems("s_cmp_gt_u32 s[sgprWaveIdx], 0")
    assert any("depends on the wave index" in p for p in wave), wave


# Wave 0's SCC after s_cmp_<relation>_<u32|i32> against 0, 1 and -1; columns: u32 with the wave index first, u32 with it
# second, i32 first, i32 second.
_WAVE_ZERO_CMP = {
    "eq": ("TFF", "TFF", "TFF", "TFF"),
    "lg": ("FTT", "FTT", "FTT", "FTT"),
    "gt": ("FFF", "FTT", "FFT", "FTF"),
    "ge": ("TFF", "TTT", "TFT", "TTF"),
    "lt": ("FTT", "FFF", "FTF", "FFT"),
    "le": ("TTT", "TFF", "TTF", "TFT"),
}
_WAVE_ZERO_SCC = (
    [("s_cmp_%s_%s %s" % (relation, kind, ("s[sgprWaveIdx], %s" if first else "%s, s[sgprWaveIdx]") % imm),
      want == "T")
     for relation, columns in _WAVE_ZERO_CMP.items()
     for (kind, first), column in zip((("u32", True), ("u32", False), ("i32", True), ("i32", False)), columns)
     for imm, want in zip(("0", "1", "-1"), column)]
    + [("s_cmp_gt_u32 s[sgprWaveIdx], 0xffffffff", False), ("s_cmp_gt_i32 s[sgprWaveIdx], 0xffffffff", True),
       ("s_cmp_lt_u32 0x80000000, s[sgprWaveIdx]", False), ("s_cmp_lt_i32 0x80000000, s[sgprWaveIdx]", True),
       # s_cmpk: a 16-bit immediate, zero-extended for u32 and sign-extended for i32
       ("s_cmpk_lt_u32 s[sgprWaveIdx], 0xffff", True), ("s_cmpk_lt_i32 s[sgprWaveIdx], 0xffff", False),
       ("s_cmpk_gt_i32 s[sgprWaveIdx], 0xffff", True), ("s_cmpk_eq_u32 s[sgprWaveIdx], 0xffff", False),
       ("s_cmpk_lt_u32 s[sgprWaveIdx], 0x8000", True), ("s_cmpk_lt_i32 s[sgprWaveIdx], 0x8000", False),
       ("s_cmpk_ge_i32 s[sgprWaveIdx], 0x8000", True), ("s_cmpk_le_i32 s[sgprWaveIdx], 0x7fff", True),
       ("s_cmpk_gt_u32 s[sgprWaveIdx], 0x7fff", False), ("s_cmpk_lg_i32 s[sgprWaveIdx], 0", False),
       # s_bitcmp of a bit of the wave index: wave 0 has every bit clear
       ("s_bitcmp0_b32 s[sgprWaveIdx], 0", True), ("s_bitcmp1_b32 s[sgprWaveIdx], 0", False),
       ("s_bitcmp0_b32 s[sgprWaveIdx], 31", True), ("s_bitcmp1_b32 s[sgprWaveIdx], 0x1f", False),
       # other SCC writers that name the wave index: both sides are followed
       ("s_bitcmp1_b32 5, s[sgprWaveIdx]", "unknown"), ("s_cmp_eq_u32 s[sgprWaveIdx], s54", "unknown"),
       ("s_and_b32 s54, s[sgprWaveIdx], 1", "unknown"), ("s_lshr_b32 s[sgprWaveIdx], s54, 5", "unknown"),
       # no SCC write, or no wave index
       ("s_mul_i32 s54, s[sgprWaveIdx], 4", None), ("s_mulk_i32 s[sgprWaveIdx], 4", None),
       ("s_mul_hi_u32 s54, s[sgprWaveIdx], s55", None), ("s_mov_b32 s54, s[sgprWaveIdx]", None),
       ("s_movk_i32 s[sgprWaveIdx], 0", None), ("s_cmov_b32 s54, s[sgprWaveIdx]", None),
       ("s_cselect_b32 s54, s[sgprWaveIdx], 0", None), ("s_cmp_eq_u32 s[sgprLoopCounterL], 0", None)])


@pytest.mark.parametrize("inst, expected", _WAVE_ZERO_SCC)
def test_wave_zero_scc_after_a_scalar_instruction(inst, expected):
    got = DP._dcpWaveZeroSccAfter(inst)
    assert (type(got), got) == (type(expected), expected), got


def _sccWritersOfTable(text):
    """(SCC writers, other scalar opcodes) of StinkyTofu's instruction table: an opcode writes SCC when the fields of
    its entry or of its DEF_BATCH name ImplicitWriteSCC or the SOPC format. Each DEF_BATCH / DEF_T macro is read whole
    and split at its entries, so the layout of the file does not matter."""
    text = " ".join(re.sub(r"//[^\n]*", "", text).split())
    writers, others = set(), set()
    for macro in re.finditer(r"\bDEF_(BATCH|T)\s*\(", text):
        depth, end = 0, len(text)
        for i in range(macro.end() - 1, len(text)):
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            if depth == 0:
                end = i
                break
        body = text[macro.end():end]
        entries = list(re.finditer(r'\w+Inst\s*,\s*"(s_\w+)"', body))
        for k, entry in enumerate(entries):
            own = body[entry.end():entries[k + 1].start() if k + 1 < len(entries) else len(body)]
            fields = body[:entries[0].start()] + own if macro.group(1) == "BATCH" else body
            writes = re.search(r"\.format\s*=\s*SOPC\b", fields) or "ImplicitWriteSCC" in fields
            (writers if writes else others).add(entry.group(1))
    return writers, others


def test_scc_writers_match_the_gfx1250_instruction_table():
    from pathlib import Path
    stinkyTofu = Path(__file__).resolve().parents[6] / "shared/stinkytofu"
    if not stinkyTofu.is_dir():
        pytest.skip("StinkyTofu is not in this checkout")
    table = stinkyTofu / "hardware/src/gfx/Gfx1250/Gfx1250Instructions.def"
    assert table.is_file(), "StinkyTofu's gfx1250 instruction table is not at %s" % table
    writers, others = _sccWritersOfTable(table.read_text())
    assert len(writers) > 30 and len(others) > 30, (len(writers), len(others))
    assert sorted(m for m in writers if not DP._dcpWritesScc(m)) == []
    assert sorted(m for m in others if DP._dcpWritesScc(m)) == []


def test_instruction_table_reader_ignores_layout():
    compact = ('DEF_BATCH(.format = SOP2,\n'
               '    SAddU32Inst, "s_add_u32", .flags = {ImplicitWriteSCC}, .logical = "SAddU32",\n'
               '    SMulI32Inst, "s_mul_i32", .logical = "SMulI32",\n'
               ')\n'
               'DEF_BATCH(.format = SOPC,\n'
               '    SCmpEqU32Inst, "s_cmp_eq_u32", .logical = "SCmpEQU32",\n'
               ')\n'
               'DEF_T(SMovkI32Inst, "s_movk_i32", .format = SOPK, .logical = "SMovkI32")\n')
    spread = ('  DEF_BATCH(\n      .format = SOP2,  // two entries\n'
              '      SAddU32Inst,\n          "s_add_u32",\n          .flags = {ImplicitWriteSCC},\n'
              '          .logical = "SAddU32",\n      SMulI32Inst, "s_mul_i32",\n          .logical = "SMulI32",\n  )\n'
              '  DEF_BATCH(.format =\n      SOPC, SCmpEqU32Inst, "s_cmp_eq_u32",\n      .logical = "SCmpEQU32",\n  )\n'
              '  DEF_T(SMovkI32Inst,\n      "s_movk_i32",\n      .format = SOPK, .logical = "SMovkI32")\n')
    assert _sccWritersOfTable(compact) == _sccWritersOfTable(spread) == ({"s_add_u32", "s_cmp_eq_u32"},
                                                                          {"s_mul_i32", "s_movk_i32"})


# The second group of _DCP_SCC_WRITERS: SCC writers the gfx1250 table did not flag when that list was written.
_SCC_WRITERS_OUTSIDE_THE_TABLE = """
    s_absdiff_i32 s_add_co_i32 s_add_co_u32 s_add_co_ci_u32 s_addk_i32 s_addk_co_i32 s_sub_co_i32 s_sub_co_u32
    s_sub_co_ci_u32 s_bfe_i32 s_bfe_i64 s_bcnt0_i32_b32 s_bcnt0_i32_b64 s_bcnt1_i32_b32 s_bcnt1_i32_b64 s_not_b32
    s_not_b64 s_nand_b32 s_nand_b64 s_nor_b32 s_nor_b64 s_xnor_b32 s_xnor_b64 s_orn2_b32 s_orn2_b64 s_and_not1_b32
    s_and_not1_b64 s_or_not1_b32 s_or_not1_b64 s_wqm_b32 s_wqm_b64 s_quadmask_b32 s_quadmask_b64 s_xor_saveexec_b32
    s_xor_saveexec_b64 s_nand_saveexec_b32 s_nand_saveexec_b64 s_nor_saveexec_b32 s_nor_saveexec_b64
    s_xnor_saveexec_b32 s_xnor_saveexec_b64 s_andn1_saveexec_b32 s_andn1_saveexec_b64 s_andn2_saveexec_b32
    s_andn2_saveexec_b64 s_orn1_saveexec_b32 s_orn1_saveexec_b64 s_orn2_saveexec_b32 s_orn2_saveexec_b64
    s_and_not0_saveexec_b32 s_and_not0_saveexec_b64 s_and_not1_saveexec_b32 s_and_not1_saveexec_b64
    s_or_not0_saveexec_b32 s_or_not0_saveexec_b64 s_or_not1_saveexec_b32 s_or_not1_saveexec_b64 s_andn1_wrexec_b32
    s_andn1_wrexec_b64 s_andn2_wrexec_b32 s_andn2_wrexec_b64 s_and_not0_wrexec_b32 s_and_not0_wrexec_b64
    s_and_not1_wrexec_b32 s_and_not1_wrexec_b64 s_barrier_leave s_barrier_signal_isfirst s_alloc_vgpr
""".split()


@pytest.mark.parametrize("mnemonic", _SCC_WRITERS_OUTSIDE_THE_TABLE)
def test_scc_writer_outside_the_gfx1250_table(mnemonic):
    assert DP._dcpWritesScc(mnemonic)


def _nestedElection(lines):
    """Line indices (outer compare, inner compare, inner branch, signal) of a nested wave-0 election."""
    code = [line.split("//")[0].strip() for line in lines]
    ops = [i for i, c in enumerate(code) if c and not c.endswith(":")]
    for a, b, c, d, e in zip(ops, ops[1:], ops[2:], ops[3:], ops[4:]):
        if (code[a] == code[c] == "s_cmp_eq_u32 s[sgprWaveIdx], 0" and code[b].startswith("s_cbranch_scc0 ")
                and code[d].startswith("s_cbranch_scc0 ") and code[e] == "s_barrier_signal -3"):
            return a, c, d, e
    raise AssertionError("no nested wave-0 election")


def _innerSkipPastTheJoin(lines, nest):
    wait = next(i for i in range(nest[3], len(lines)) if lines[i].split("//")[0].strip() == "s_barrier_wait -3")
    lines.insert(wait + 1, "label_NestedPastJoin:")
    lines[nest[2]] = "s_cbranch_scc0 label_NestedPastJoin"


def _waitInsideTheElections(lines, nest):
    lines.insert(nest[1], "s_barrier_wait -3")


def _innerElectionOnAnotherWave(lines, nest):
    lines[nest[1]] = "s_cmp_eq_u32 s[sgprWaveIdx], 1"


def _branchOntoTheSignal(lines, nest):
    lines.insert(nest[3], "label_NestedSignal:")
    lines.insert(nest[0], "s_cbranch_vccz label_NestedSignal")


def _branchOntoTheInnerElection(lines, nest):
    lines.insert(nest[1], "label_NestedInner:")
    lines.insert(nest[0], "s_cbranch_vccz label_NestedInner")


def _foreignInstructionBetweenTheElections(lines, nest):
    lines.insert(nest[1], "s_nop 0")


_NESTED_ELECTIONS = [
    (_branchOntoTheInnerElection, "depends on the wave index"),
    (_foreignInstructionBetweenTheElections, "depends on the wave index"),
    (_innerSkipPastTheJoin, "depends on the wave index"),
    (_waitInsideTheElections, "depends on the wave index"),
    (_innerElectionOnAnotherWave, "depends on the wave index"),
    (_branchOntoTheSignal, "depends on the wave index"),
]


@pytest.mark.parametrize("edit, expected", _NESTED_ELECTIONS)
@pytest.mark.parametrize("scheduleIterAlg", [0, 4])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _HANDSHAKE_PAIRS)
def test_handshake_checker_reads_nested_wave_zero_elections(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, scheduleIterAlg,
        edit, expected):
    # Only TDMFuse=1 kernels carry the nested election (InitCIterWmma's clone of the pre-signal).
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, 1, scheduleIterAlg)
    lines = asm.splitlines()
    edit(lines, _nestedElection(lines))
    problems = dcpClusterHandshakeViolations("\n".join(lines), thin)
    assert (problems == []) if expected is None else any(expected in p for p in problems), problems


# HalfPLR at TDMFuse 1 halves only the single-buffered side (A takes bit 0, B bit 1) and needs
# InitCIterWmma 1 under a cluster; TDMFuse 0 also takes 0; with MX scales on both tensors 2/3 reject HalfPLR.
_HALFPLR_HANDSHAKES = [case[:4] + (halfPLR,) + case[4:] + (initC,) for case in _HANDSHAKE_CASES if case[4] < 2
                       for halfPLR in ((1, 2, 3) if case[4] == 0 else (1 if case[3] == "A" else 2,))
                       for initC in ((0, 1) if case[4] == 0 else (1,))]


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, halfPLR, tdmFuse, scheduleIterAlg, initCIterWmma",
                         _HALFPLR_HANDSHAKES)
def test_halfplr_gives_every_loop_copy_its_own_handshake(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, halfPLR, tdmFuse,
        scheduleIterAlg, initCIterWmma):
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse, scheduleIterAlg,
                        HalfPLR=halfPLR, InitCIterWmma=initCIterWmma)
    assert dcpClusterHandshakeViolations(asm, thin) == []
    loop = asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]
    assert loop.count("dcp cluster signal") == loop.count("dcp cluster wait") == 3, loop.count("dcp cluster")
    assert _halfPlrUnmasked(asm) == [] and _halfPlrUnmasked(_withoutLoopMasks(asm))


def _copyHandshake(lines, copy):
    """(elected cluster signal, the cluster wait after it) of one main-loop copy."""
    code = [line.split("//")[0].strip() for line in lines]
    begin = code.index("label_LoopBeginL:")
    sig = [i for i in range(begin, len(code))
           if code[i] == "s_barrier_signal -3" and "DcpCSigSkip" in code[i - 1]][copy]
    return sig, code.index("s_barrier_wait -3", sig + 1)


def _signalTwiceInTheCopy(lines, sig, wait):
    skip = lines[sig - 1].split()[1] + "X"
    lines[sig + 1:sig + 1] = [lines[sig - 2], "s_cbranch_scc0 " + skip, lines[sig], skip + ":"]


def _dropHandshakeUnderARenamedLoop(lines, sig, wait):
    _dropHandshake(lines, sig, wait)
    lines[:] = [re.sub(r"\blabel_LoopBeginL\b", "label_DcpRenamedLoop", line) for line in lines]


_BROKEN_COPIES = [
    (_dropHandshake, "copy 1 holds 0 cluster handshakes"),
    (_signalTwiceInTheCopy, "copy 1 holds 2 cluster handshakes"),
    (_bypassTheHandshake, "leaves copy 1 on a wave-0 path that skips its cluster signal"),
    (_dropHandshakeUnderARenamedLoop, "label_DcpRenamedLoop copy 1 holds 0 cluster handshakes"),
]


@pytest.mark.parametrize("edit, expected", _BROKEN_COPIES)
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, halfPLR, tdmFuse, scheduleIterAlg, initCIterWmma",
                         _HALFPLR_HANDSHAKES)
def test_handshake_checker_flags_a_broken_halfplr_loop_copy(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, halfPLR, tdmFuse,
        scheduleIterAlg, initCIterWmma, edit, expected):
    lines = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse, scheduleIterAlg,
                          HalfPLR=halfPLR, InitCIterWmma=initCIterWmma).splitlines()
    edit(lines, *_copyHandshake(lines, 1))
    problems = dcpClusterHandshakeViolations("\n".join(lines), thin)
    assert any(expected in problem for problem in problems), problems


# (PrefetchGlobalReadA, PrefetchGlobalReadB, MatrixInstruction, DepthU): the single-buffered tensor
# spans all four waves, A on [4,1] and B on [1,4].
_SEGMENT_INTERLEAVE_PAIRS = [(1, 2, [16, 16, 128, 1, 1, 1, 32, 4, 1], 256),
                             (2, 1, [16, 16, 128, 1, 1, 4, 4, 1, 4], 512)]


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("tdmFuse", [0, 1])
@pytest.mark.parametrize("pgrA, pgrB, mi, depthU", _SEGMENT_INTERLEAVE_PAIRS)
def test_divergent_segment_interleave_puts_the_single_buffered_comps_around_a_block(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, mi, depthU, tdmFuse, clustered):
    thin, thick, first = ("A", "B", "MXSB") if pgrA < pgrB else ("B", "A", "A")
    clusterDim = ([2, 1] if thin == "A" else [1, 2]) if clustered else [1, 1]
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=mi, DepthU=depthU, TDMFuse=tdmFuse,
                       LDSTrInst=False, ClusterDim=clusterDim, LDSSegmentInterleave=1,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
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
    assert not clustered or dcpClusterHandshakeViolations(asm, thin) == []


# HalfPLR halves each wave tile, so A single-buffered on [4,1] (wave tile 1 along A) takes HalfPLR 2 only.
_SEGMENT_INTERLEAVE_HALFPLR = [pair + (halfPLR,) for pair in _SEGMENT_INTERLEAVE_PAIRS
                               for halfPLR in ((2,) if pair[0] < pair[1] else (1, 2, 3))]
# A single-buffered on a wave tile of 2 along A, so it can halve A as well.
_SEGMENT_INTERLEAVE_HALFPLR += [(1, 2, [16, 16, 128, 1, 1, 2, 16, 4, 1], 512, halfPLR) for halfPLR in (1, 2, 3)]
_LR_SWAP_INIT = re.compile(r"v_add_nc_u32 v\[vgprLocalReadSwapAddr(\w+?)(?:-\d+)?\], (\d+), ")


@pytest.mark.parametrize("tdmFuse", [0, 1])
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


def _halfPlrUnmasked(asm):
    """Main-loop TDM loads and increment selects not masked by the loop-counter test since the last use."""
    lines = asm.splitlines()
    begin = lines.index("label_LoopBeginL:")
    end = next(i for i in range(begin, len(lines)) if re.search(r"s_cbranch_scc[01] label_LoopBeginL\b", lines[i]))
    masked, unmasked, compare = set(), [], ""
    for line in lines[begin:end]:
        if re.match(r"\s*s_(?:bit)?cmp", line):
            compare = line
        mask = _HALFPLR_MASK.match(line)
        if mask and "sgprLoopCounterL" in compare:
            masked.add(mask.group(1))
            continue
        use = _HALFPLR_MASKED.match(line)
        if use:
            reg = use.group(1) + "+0" if use.group(1) else use.group(2)
            if reg not in masked:
                unmasked.append(line.strip())
            masked.discard(reg)
    return unmasked


def _withoutLoopMasks(asm):
    """asm with every HalfPLR mask after label_LoopBeginL dropped, the positive control of _halfPlrUnmasked."""
    lines = asm.splitlines()
    begin = lines.index("label_LoopBeginL:")
    return "\n".join("s_nop 0" if i > begin and _HALFPLR_MASK.match(line) else line for i, line in enumerate(lines))


@pytest.mark.parametrize("scheduleIterAlg", [0, 4])
@pytest.mark.parametrize("halfPLR", [1, 2, 3])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_halfplr_masks_every_last_trip_fill_of_a_divergent_tdmfuse1_pair(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, halfPLR, scheduleIterAlg):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1, HalfPLR=halfPLR, ScheduleIterAlg=scheduleIterAlg,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-2000:])
    loop = asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]
    loads = re.findall(r"tensor_load_to_lds s\[sgpr(tdm\w+Group0):", loop)
    assert sorted(set(loads)) == ["tdmAGroup0", "tdmBGroup0"] and len(loads) == 6, loads
    assert _halfPlrUnmasked(asm) == []
    assert _halfPlrUnmasked(asm.replace("s_cmov_b32 s[sgprtdmBGroup0+0], 0", "s_nop 0"))


def test_divergent_segment_interleave_names_why_it_cannot_apply(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, LDSTrInst=False, LDSSegmentInterleave=1)
    assert sol.get("Valid") is not True and "interleaves both tensors" in out, out


def _loopTestAsUnsignedLe(lines, sig, wait):
    lines[:] = [re.sub(r"^(\s*)s_cmp_eq_u32( s\[sgprLoopCounterL\], (?:0x0|0)\b)", r"\1s_cmp_le_u32\2", line)
                for line in lines]


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse, scheduleIterAlg", _HANDSHAKE_CASES)
def test_handshake_checker_reads_an_unsigned_le_zero_loop_test_like_eq(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse,
        scheduleIterAlg):
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse,
                        scheduleIterAlg)
    edited = _mutate(asm, _loopTestAsUnsignedLe)
    assert edited != asm
    assert dcpClusterHandshakeViolations(edited, thin, _thinSet(thin, tdmFuse)) == []
    signed = edited.replace("s_cmp_le_u32 s[sgprLoopCounterL]", "s_cmp_le_i32 s[sgprLoopCounterL]")
    assert dcpClusterHandshakeViolations(signed, thin, _thinSet(thin, tdmFuse)) != []


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse, scheduleIterAlg", _HANDSHAKE_CASES)
def test_handshake_checker_reads_a_long_jump_back_edge_like_a_branch(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse,
        scheduleIterAlg):
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse,
                        scheduleIterAlg)
    assert dcpClusterHandshakeViolations(_mutate(asm, _closeTheLoopWithALongJump), thin, _thinSet(thin, tdmFuse)) == []


# (PrefetchGlobalReadA, PrefetchGlobalReadB, ClusterDim, TDMFuse): A single-buffered with its scale on its own
# set, and B single-buffered with MXSB riding A's set.
_HANDSHAKE_SOLUTIONS = [(1, 2, [2, 1], 0), (2, 1, [1, 2], 2)]


def _handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ScheduleIterAlg=4,
                       ClusterDim=clusterDim, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, out
    return sol


DCP_HANDSHAKE_FAILED = 13


def _recordOverflowCodes(monkeypatch):
    """overflowedResources of every kernel emitted while the patch is active."""
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    codes, getSource = [], KernelWriterAssembly.getSourceFileString

    def recordCode(writer, kernel):
        result = getSource(writer, kernel)
        codes.append(writer.states.overflowedResources)
        return result
    monkeypatch.setattr(KernelWriterAssembly, "getSourceFileString", recordCode)
    return codes


def _recordWarnings(monkeypatch):
    import tensilelite.KernelWriter as kernelWriter
    warnings = []
    monkeypatch.setattr(kernelWriter, "printWarning", warnings.append)
    return warnings


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse", _HANDSHAKE_SOLUTIONS)
def test_a_broken_emitted_handshake_fails_the_kernel(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB, clusterDim, tdmFuse):
    import tensilelite.KernelWriter as kernelWriter
    calls = []

    def broken(asm, *args):
        calls.append(args)
        return ["broken"]

    monkeypatch.setattr(kernelWriter, "dcpClusterHandshakeViolations", broken)
    warnings, codes = _recordWarnings(monkeypatch), _recordOverflowCodes(monkeypatch)
    errs, _ = _emitDerived(_handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse),
                           assembler)
    thin = "A" if pgrA < pgrB else "B"
    assert calls == [(thin, _thinSet(thin, tdmFuse))], calls
    assert errs == [-2] and any("cluster handshake broken: broken" in w for w in warnings), (errs, warnings)
    assert codes == [DCP_HANDSHAKE_FAILED], codes


def _editAheadOfTheHandshake(monkeypatch, edit, check=None):
    """Run edit(leaves after the barrier, owner, position) at the workgroup barrier ahead of every
    late fill's refill, then the handshake insertion, then check()."""
    from tensilelite.KernelWriter import KernelWriter, moduleLeaves, moduleTree
    insert = KernelWriter._dcpInsertClusterHandshake

    def edited(writer, kernel, rootModule):
        lates = [late for late in moduleTree(rootModule) if late.name.startswith("TDM decoupled late fill ")]
        assert lates
        for late in lates:
            flat = list(moduleLeaves(late))
            load = next(i for i, (item, _, _) in enumerate(flat) if type(item).__name__ == "TensorLoadToLds")
            anchor = next(i for i in range(load - 1, -1, -1) if type(flat[i][0]).__name__ == "SBarrier")
            edit(flat[anchor + 1:], *flat[anchor][1:])
        result = insert(writer, kernel, rootModule)
        if check:
            check()
        return result

    monkeypatch.setattr(KernelWriter, "_dcpInsertClusterHandshake", edited)


@pytest.mark.parametrize("controlFlow", ["label", "long branch"])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse", _HANDSHAKE_SOLUTIONS)
def test_handshake_insertion_fails_on_control_flow_before_scc_is_rewritten(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB, clusterDim, tdmFuse, controlFlow):
    from rocisa.code import Label
    from rocisa.container import ContinuousRegister
    from rocisa.instruction import SLongBranchPositive

    def controlFlowAfterTheAnchor(after, owner, pos):
        target = Label("DcpTestJump", "")
        added = ([Label("DcpTestJoin", "")] if controlFlow == "label" else
                 [SLongBranchPositive(target, ContinuousRegister(idx=0, size=3)), target])
        items = list(owner.items())
        owner.setItems(items[:pos + 1] + added + items[pos + 1:])

    warnings, codes = _recordWarnings(monkeypatch), _recordOverflowCodes(monkeypatch)
    _editAheadOfTheHandshake(monkeypatch, controlFlowAfterTheAnchor)
    errs, _ = _emitDerived(_handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse),
                           assembler)
    assert errs == [-2] and any("control flow prevents proving SCC dead" in w for w in warnings), \
        (errs, warnings)
    assert codes == [DCP_HANDSHAKE_FAILED], codes


def _sccDefAndUse():
    """An SCC write and a read of it that leave every SGPR as it was."""
    from rocisa.container import sgpr
    from rocisa.instruction import SCmpEQU32, SCSelectB32
    return (SCmpEQU32(src0=sgpr("WaveIdx"), src1=sgpr("WaveIdx"), comment="dcp test scc def"),
            SCSelectB32(dst=sgpr("WaveIdx"), src0=sgpr("WaveIdx"), src1=sgpr("WaveIdx"), comment="dcp test scc use"))


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse", _HANDSHAKE_SOLUTIONS)
def test_handshake_insertion_lifts_the_barrier_over_the_scc_def_of_a_read_after_it(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB, clusterDim, tdmFuse):
    owners, orders = [], []

    def defAheadReadAfter(after, owner, pos):
        define, use = _sccDefAndUse()
        items = list(owner.items())
        owner.setItems(items[:pos] + [define, items[pos], use] + items[pos + 1:])
        owners.append(owner)

    def order():
        for owner in owners:
            text = [str(item) for item in owner.items()]
            orders.append(tuple([i for i, t in enumerate(text) if s in t]
                                for s in ("dcp cluster signal", "dcp test scc def", "dcp test scc use")))

    warnings = _recordWarnings(monkeypatch)
    _editAheadOfTheHandshake(monkeypatch, defAheadReadAfter, order)
    errs, _ = _emitDerived(_handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse),
                           assembler)
    assert errs == [0] and not any("cluster handshake" in w for w in warnings), (errs, warnings)
    # The election writes SCC, so it lands ahead of the def instead of between the def and its read.
    assert orders and all(len(sig) == len(define) == len(use) == 1 and sig[0] < define[0] == use[0] - 1
                          for sig, define, use in orders), orders


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse", _HANDSHAKE_SOLUTIONS)
def test_handshake_insertion_fails_when_scc_stays_live_across_the_barrier(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB, clusterDim, tdmFuse):
    from rocisa.container import sgpr
    from rocisa.instruction import SMovB32

    def defGapRead(after, owner, pos):
        define, use = _sccDefAndUse()
        gap = SMovB32(dst=sgpr("WaveIdx"), src=sgpr("WaveIdx"), comment="dcp test gap")
        items = list(owner.items())
        owner.setItems(items[:pos] + [define, gap, items[pos], use] + items[pos + 1:])

    warnings, codes = _recordWarnings(monkeypatch), _recordOverflowCodes(monkeypatch)
    _editAheadOfTheHandshake(monkeypatch, defGapRead)
    errs, _ = _emitDerived(_handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse),
                           assembler)
    assert errs == [-2] and any("SCC is live after its workgroup barrier" in w for w in warnings), (errs, warnings)
    assert codes == [DCP_HANDSHAKE_FAILED], codes


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse", _HANDSHAKE_SOLUTIONS)
def test_handshake_insertion_fails_when_nothing_after_the_barrier_touches_scc(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB, clusterDim, tdmFuse):
    from rocisa.instruction import SNop

    def neutralAfter(after, owner, pos):
        for item, own, at in after:
            if type(item).__name__.startswith(("S", "Label")):
                items = list(own.items())
                items[at] = SNop(waitState=0, comment="dcp test no scc")
                own.setItems(items)

    warnings, codes = _recordWarnings(monkeypatch), _recordOverflowCodes(monkeypatch)
    _editAheadOfTheHandshake(monkeypatch, neutralAfter)
    errs, _ = _emitDerived(_handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse),
                           assembler)
    assert errs == [-2] and any("cannot prove SCC dead after its workgroup barrier" in w for w in warnings), \
        (errs, warnings)
    assert codes == [DCP_HANDSHAKE_FAILED], codes


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse", _HANDSHAKE_SOLUTIONS)
def test_handshake_insertion_fails_on_an_unclassified_instruction_after_the_barrier(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB, clusterDim, tdmFuse):
    from rocisa.container import HWRegContainer, sgpr
    from rocisa.instruction import SCmpEQU32, SGetRegB32

    def statusReadThenWrite(after, owner, pos):
        # s_getreg_b32 of HW_REG_STATUS reads SCC, and no SCC prefix names SGetRegB32.
        read = SGetRegB32(dst=sgpr("WaveIdx"), src=HWRegContainer(reg="HW_REG_STATUS", value=[0, 1]))
        write = SCmpEQU32(src0=sgpr("WaveIdx"), src1=sgpr("WaveIdx"), comment="dcp test scc def")
        items = list(owner.items())
        owner.setItems(items[:pos + 1] + [read, write] + items[pos + 1:])

    warnings, codes = _recordWarnings(monkeypatch), _recordOverflowCodes(monkeypatch)
    _editAheadOfTheHandshake(monkeypatch, statusReadThenWrite)
    errs, _ = _emitDerived(_handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse),
                           assembler)
    assert errs == [-2] and any("SGetRegB32 after its workgroup barrier may read SCC" in w for w in warnings), \
        (errs, warnings)
    assert codes == [DCP_HANDSHAKE_FAILED], codes


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse", _HANDSHAKE_SOLUTIONS)
def test_handshake_insertion_passes_over_instructions_that_cannot_read_scc(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB, clusterDim, tdmFuse):
    from rocisa.code import TextBlock
    from rocisa.container import vgpr
    from rocisa.instruction import SNop, VMovB32

    def neutralAfterTheAnchor(after, owner, pos):
        items = list(owner.items())
        owner.setItems(items[:pos + 1] + [SNop(waitState=0), VMovB32(dst=vgpr(0), src=vgpr(0)),
                                          TextBlock("// dcp test comment\n")] + items[pos + 1:])

    warnings = _recordWarnings(monkeypatch)
    _editAheadOfTheHandshake(monkeypatch, neutralAfterTheAnchor)
    errs, _ = _emitDerived(_handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse),
                           assembler)
    assert errs == [0] and not any("cluster handshake" in w for w in warnings), (errs, warnings)


def test_handshake_checker_needs_a_loop_with_a_tensor_load():
    asm = "\n".join(["s_cmp_eq_u32 s[sgprWaveIdx], 0", "s_cbranch_scc0 label_DcpCSigSkip_0", DP._DCP_CLUSTER_SIGNAL,
                     "label_DcpCSigSkip_0:", "tensor_load_to_lds s[0:3], s[4:11]", "s_endpgm"])
    problems = dcpClusterHandshakeViolations(asm, "A")
    assert "no loop with a tensor load outside the tail loop" in problems, problems


def _editTheTreeAheadOfTheHandshake(monkeypatch, edit):
    """Hand the handshake insertion edit(rootModule) in place of the tree it would walk."""
    from tensilelite.KernelWriter import KernelWriter
    insert = KernelWriter._dcpInsertClusterHandshake

    def edited(writer, kernel, rootModule):
        return insert(writer, kernel, edit(rootModule))

    monkeypatch.setattr(KernelWriter, "_dcpInsertClusterHandshake", edited)


def _noLateFill(root):
    from rocisa.code import Module
    return Module("dcp test: no late fill")


def _lateFillTwice(root):
    from tensilelite.KernelWriter import moduleTree
    root.add(next(m for m in moduleTree(root) if m.name.startswith("TDM decoupled late fill ")))
    return root


def _dropTheRefill(after, owner, pos):
    for _, own, _ in after:
        own.setItems([item for item in own.items() if type(item).__name__ != "TensorLoadToLds"])


def _dropTheReadBarrier(after, owner, pos):
    items = list(owner.items())
    owner.setItems(items[:pos] + items[pos + 1:])


def _readBetweenTheDrainAndTheBarrier(after, owner, pos):
    from rocisa.container import DSModifiers, vgpr
    from rocisa.instruction import DSLoadB32
    read = DSLoadB32(dst=vgpr(0), src=vgpr(0), ds=DSModifiers(offset=0), comment="dcp test undrained read")
    items = list(owner.items())
    owner.setItems(items[:pos] + [read] + items[pos:])


_BROKEN_LATE_FILLS = [
    (_editTheTreeAheadOfTheHandshake, _noLateFill, "no late fill module"),
    (_editTheTreeAheadOfTheHandshake, _lateFillTwice, "a late fill module occurs more than once"),
    (_editAheadOfTheHandshake, _dropTheRefill, "holds no tensor load"),
    (_editAheadOfTheHandshake, _dropTheReadBarrier, "no workgroup barrier ahead of the"),
    (_editAheadOfTheHandshake, _readBetweenTheDrainAndTheBarrier,
     "LDS reads are not drained before its workgroup barrier"),
]


@pytest.mark.parametrize("hook, edit, why", _BROKEN_LATE_FILLS)
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, tdmFuse", _HANDSHAKE_SOLUTIONS)
def test_handshake_insertion_fails_on_a_broken_late_fill(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB, clusterDim, tdmFuse, hook, edit, why):
    warnings, codes = _recordWarnings(monkeypatch), _recordOverflowCodes(monkeypatch)
    hook(monkeypatch, edit)
    errs, _ = _emitDerived(_handshakeSolution(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse),
                           assembler)
    assert errs == [-2] and any("no decoupled-PGR cluster handshake: " in w and why in w for w in warnings), \
        (errs, warnings)
    assert codes == [DCP_HANDSHAKE_FAILED], codes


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


# ---------------------------------------------------------------------------
# _dcpRelaxThickTextGate on hand-written assembly (no toolchain).
# ---------------------------------------------------------------------------
class _ThickWaitWriter:
    def __init__(self):
        self.states = types.SimpleNamespace(overflowedResources=0)

    def setOverflowedResources(self, kernel, code):
        # Record the code only; stopping on it is KernelWriter.stopOnOverflowedResources'
        # job (test_overflowed_resources_fail_fast.py).
        self.states.overflowedResources = code


def _applyThickWait(kernel, asm):
    from tensilelite.KernelWriter import KernelWriter

    writer = _ThickWaitWriter()
    return KernelWriter._dcpRelaxThickTextGate(writer, kernel, asm)


DCP_THICK_WAIT_UNCOVERED = 11


def _thickWaitRejects(kernel, asm):
    """The overflowedResources code the pass set, or 0 if it accepted."""
    from tensilelite.KernelWriter import KernelWriter

    writer = _ThickWaitWriter()
    KernelWriter._dcpRelaxThickTextGate(writer, kernel, asm)
    return writer.states.overflowedResources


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


def _fillBlock(tc, body=0, wait="s_wait_tensorcnt 0", clone=False, paired=False):
    """One fill block: unpaired `[label, body..., wait]`; paired `[body..., label]` (no wait)."""
    name = "label_InitCIterWmma_label_DcpEarlyFill%sEnd_0" % tc if clone \
        else "label_DcpEarlyFill%sEnd" % tc
    fill = ["  tensor_load_to_lds %d" % i for i in range(body)]
    if paired:
        assert wait == "s_wait_tensorcnt 0", \
            "the paired layout carries no wait inside the fill block"
        return fill + ["%s:" % name]
    lines = ["%s:" % name] + fill
    if wait is not None:
        lines.append(wait)
    return lines


def _asm(*blocks, **kwargs):
    tail = kwargs.pop("tail", ["label_DcpLateFillAEnd:", "s_endpgm"])
    assert not kwargs, kwargs
    lines = ["label_LoopBeginL:"]
    for block in blocks:
        lines += block
    lines += tail
    return "".join(line + "\n" for line in lines)


def test_thick_wait_retags_the_body_and_the_iter0_clone():
    asm = _asm(_fillBlock("B", clone=True), _fillBlock("B"))
    out = _applyThickWait(_thickWaitKernel(InitCIterWmma=1), asm)
    assert out.count("s_wait_tensorcnt 2") == 2
    assert "s_wait_tensorcnt 0" not in out


def test_thick_wait_accepts_one_retag_when_iter0_is_not_cloned():
    asm = _asm(_fillBlock("B"))
    out = _applyThickWait(_thickWaitKernel(), asm)
    assert out.count("s_wait_tensorcnt 2") == 1


def test_thick_wait_ignores_header_copies_that_carry_no_tensorcnt_wait():
    asm = _asm(_fillBlock("B", clone=True), _fillBlock("B"),
               _fillBlock("B", wait=None))
    out = _applyThickWait(_thickWaitKernel(InitCIterWmma=1), asm)
    assert out.count("s_wait_tensorcnt 2") == 2


def test_thick_wait_finds_the_wait_in_a_long_fill_block():
    asm = _asm(_fillBlock("B", body=400, clone=True), _fillBlock("B", body=400))
    out = _applyThickWait(_thickWaitKernel(InitCIterWmma=1), asm)
    assert out.count("s_wait_tensorcnt 2") == 2


@pytest.mark.parametrize("pgrA, pgrB, thick, thin", [(1, 2, "B", "A"), (2, 1, "A", "B")])
def test_thick_wait_only_retags_the_double_buffered_tensor(pgrA, pgrB, thick, thin):
    asm = _asm(_fillBlock(thick), _fillBlock(thin))
    out = _applyThickWait(_thickWaitKernel(pgrA, pgrB), asm)
    assert out.count("s_wait_tensorcnt 2") == 1
    assert out.count("s_wait_tensorcnt 0") == 1


def test_thick_wait_leaves_equal_pairs_untouched():
    asm = _asm(_fillBlock("B"))
    assert _applyThickWait(_thickWaitKernel(2, 2), asm) == asm


def test_thick_wait_does_not_claim_a_wait_past_the_next_fill_label():
    asm = _asm(_fillBlock("B", wait=None), tail=["label_DcpLateFillAEnd:",
                                                 "s_wait_tensorcnt 0", "s_endpgm"])
    assert _applyThickWait(_thickWaitKernel(), asm) == asm
    assert _thickWaitRejects(_thickWaitKernel(), asm) == 0


def test_thick_wait_accepts_a_schedule_that_merges_the_two_gates():
    asm = _asm(_fillBlock("B", clone=True, wait=None), _fillBlock("B"))
    out = _applyThickWait(_thickWaitKernel(InitCIterWmma=1), asm)
    assert out.count("s_wait_tensorcnt 2") == 1
    assert "s_wait_tensorcnt 0" not in out


def test_thick_wait_shortfall_drops_one_kernel_instead_of_the_build():
    asm = _asm(["label_DcpEarlyFillBEnd:",
                "ds_load_b128 v[0:3], v[64] offset:128",
                "s_wait_tensorcnt 0"], tail=["s_endpgm"])
    assert _thickWaitRejects(_thickWaitKernel(), asm) == DCP_THICK_WAIT_UNCOVERED


def test_thick_wait_refuses_to_walk_past_the_thick_gate_to_the_thin_drain():
    asm = _asm(_fillBlock("B", wait="s_wait_tensorcnt 3"),
               tail=["s_wait_tensorcnt 0", "s_endpgm"])
    assert _thickWaitRejects(_thickWaitKernel(), asm) == DCP_THICK_WAIT_UNCOVERED


@pytest.mark.parametrize("emitted", [1, 2], ids=["stronger", "exactly-relaxed"])
def test_thick_wait_accepts_a_gate_already_strong_enough(emitted):
    asm = _asm(_fillBlock("B", wait="s_wait_tensorcnt %d" % emitted),
               tail=["s_wait_tensorcnt 0", "s_endpgm"])
    assert _thickWaitRejects(_thickWaitKernel(), asm) == 0


# ---------------------------------------------------------------------------
# Paired arm: text pass is a no-op. Pin against `[body..., label]`.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("asmArgs, asmKwargs", [
    # paired layout: [body..., label]
    (((("B", 8, True),),), {}),
    # across the InitCIterWmma region clone and a long fill body
    (((("B", 400, True, True), ("B", 400, True)),), {}),
    # a gate the wait-count insertion pass already emitted as 1, and a wider 2
    (((("B", 4, True),),), {"tail": ["s_wait_tensorcnt 1", "s_endpgm"]}),
    (((("B", 4, True),),), {"tail": ["s_wait_tensorcnt 2", "s_endpgm"]}),
    # a thick fill that emitted no label at all
    (((("A", 0, True),),), {"tail": ["s_endpgm"]}),
], ids=["production", "clone+long", "gate1", "gate2", "unlabelled"])
def test_thick_wait_paired_is_a_no_op(asmArgs, asmKwargs):
    blocks = [_fillBlock(tc, body=body, paired=paired,
                         clone=(rest[0] if rest else False))
              for (tc, body, paired, *rest) in asmArgs[0]]
    asm = _asm(*blocks, **asmKwargs)
    assert _applyThickWait(_thickWaitKernel(TDMFuse=1), asm) == asm


def test_thick_wait_paired_leaves_a_downstream_zero_wait_alone():
    asm = _asm(_fillBlock("B", body=8, paired=True),
               tail=["s_wait_tensorcnt 0", "label_DcpLateFillAEnd:", "s_endpgm"])
    out = _applyThickWait(_thickWaitKernel(TDMFuse=1), asm)
    assert out == asm
    assert "s_wait_tensorcnt 1" not in out
    assert out.count("s_wait_tensorcnt 0") == 1


@pytest.mark.parametrize("pgrA, pgrB, thick", [(1, 2, "B"), (2, 1, "A")])
def test_thick_wait_target_follows_the_label_the_fill_emitted(pgrA, pgrB, thick):
    other = "A" if thick == "B" else "B"
    asm = _asm(_fillBlock(other), tail=["s_endpgm"])
    assert _thickWaitRejects(_thickWaitKernel(pgrA, pgrB), asm) == DCP_THICK_WAIT_UNCOVERED


# ---------------------------------------------------------------------------
# Thick-first issue order: s_wait_tensorcnt N is age-ordered on one counter.
# ---------------------------------------------------------------------------
def _issueOrder(pgrA, pgrB, *args):
    from tensilelite.KernelWriter import KernelWriter

    writer = _ThickWaitWriter()
    return KernelWriter._dcpThickThinIssueOrder(
        writer, _thickWaitKernel(pgrA, pgrB), *args)


@pytest.mark.parametrize("pgrA, pgrB, expected", [
    (1, 2, ("B", "A")),
    (2, 1, ("A", "B")),
    (2, 2, ("A", "B")),
    (1, 1, ("A", "B")),
])
def test_dcp_thick_thin_issue_order_puts_the_thick_tensor_first(pgrA, pgrB, expected):
    assert _issueOrder(pgrA, pgrB) == expected


def test_dcp_thick_thin_issue_order_is_a_pure_swap_of_its_arguments():
    tpA, tpB = object(), object()
    assert _issueOrder(1, 2, tpA, tpB) == (tpB, tpA)
    assert _issueOrder(2, 1, tpA, tpB) == (tpA, tpB)


@pytest.mark.parametrize("pgrA, pgrB, thick, thin", [(1, 2, "B", "A"), (2, 1, "A", "B")])
def test_the_ordered_pair_is_the_pair_the_emission_is_gated_on(pgrA, pgrB, thick, thin):
    assert _issueOrder(pgrA, pgrB) == (thick, thin)

    relaxed = _applyThickWait(_thickWaitKernel(pgrA, pgrB), _asm(_fillBlock(thick)))
    assert relaxed.count("s_wait_tensorcnt 2") == 1, \
        "the thick tensor named by the helper is not the one whose gate was relaxed"

    assert _thickWaitRejects(_thickWaitKernel(pgrA, pgrB), _asm(_fillBlock(thin), tail=["s_endpgm"])) == DCP_THICK_WAIT_UNCOVERED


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


# (pair, single-buffered side, TDMFuse, a member of the double-buffered set, missed by the default classification)
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse, member, missedByDefault", [
    (2, 1, [1, 2], "B", 2, "MXSB", True),
    (1, 2, [2, 1], "A", 2, "B", False),
    (2, 1, [1, 2], "B", 3, "A", False),
])
def test_handshake_checker_flags_a_double_buffered_set_load_in_the_window(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse, member,
        missedByDefault):
    asm = _handshakeAsm(gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, tdmFuse, 4)
    lines, code, sig, wait = _handshakeLines(asm)
    load = next(line for line in code if line.startswith("tensor_load_to_lds"))
    lines.insert(wait, re.sub(r"tdm\w+?Group", "tdm%sGroup" % member, load))
    expected = "a double-buffered tensor load precedes its cluster wait"
    assert any(expected in p for p in dcpClusterHandshakeViolations("\n".join(lines), thin, _thinSet(thin, tdmFuse)))
    # The default classification takes the single-buffered tensor's own scale as single-buffered.
    assert missedByDefault != any(expected in p for p in dcpClusterHandshakeViolations("\n".join(lines), thin))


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


@pytest.mark.parametrize("name", sorted(TDM_GROUPS))
@pytest.mark.parametrize("pgrA,pgrB,shape", PAIRS)
def test_owner_over_the_full_row_by_pair_cross_product(
        name, pgrA, pgrB, shape, monkeypatch):
    monkeypatch.setattr(TF, "tdmGrouping", lambda _s: TDM_GROUPS[name])
    state = ks(pgrA=pgrA, pgrB=pgrB)
    gate = decoupledThickGateRelaxation(state)
    if shape != "divergent":
        assert gate is None
        return
    assert gate is not None, (
        "every divergent pair here is thin on one block, and an issue declares "
        "every LDS region it fills whatever set it rides, so each row earns a "
        "relaxation; the %s row returned None, which is the fuse-gated-presence "
        "bug" % name)
    if ROW_SEPARATES_AB[name]:
        assert gate.mechanism == DCP_THICK_GATE_TOKENS
    else:
        assert gate.mechanism == DCP_THICK_GATE_TEXT
    assert gate.tensorcnt == DCP_THICK_GATE_SUPPORTED[gate.mechanism](state)


@pytest.mark.parametrize("pgrA,pgrB,shape", PAIRS)
def test_presence_follows_the_pair_not_the_fuse_integer(pgrA, pgrB, shape):
    present = {
        fuse: decoupledThickGateRelaxation(ks(fuse=fuse, pgrA=pgrA, pgrB=pgrB)) is not None
        for fuse in sorted(TDM_FUSE_GROUPING)
    }
    assert present == {fuse: shape == "divergent"
                       for fuse in sorted(TDM_FUSE_GROUPING)}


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


@pytest.mark.parametrize("why,override", DECLINES)
def test_declined_fusion_never_gets_disjoint_tokens(why, override):
    gate = decoupledThickGateRelaxation(ks(fuse=1, **override))
    assert gate is not None, why
    assert gate.mechanism == DCP_THICK_GATE_TEXT, (
        "TDMFuse=1 declined on %s shares one descriptor set, so its tensor ops "
        "share a token and cannot be drained independently; handing it "
        "DCP_THICK_GATE_TOKENS would gate reads on data that has not landed" % why)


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


def test_supported_counts_match_the_documented_mechanisms():
    assert sorted(DCP_THICK_GATE_SUPPORTED) == sorted([DCP_THICK_GATE_TEXT,
                                                       DCP_THICK_GATE_TOKENS])
    assert DCP_THICK_GATE_SUPPORTED[DCP_THICK_GATE_TOKENS](ks()) == 1
    assert DCP_THICK_GATE_SUPPORTED[DCP_THICK_GATE_TEXT](ks()) == 2
    scaleLess = ks(ProblemType={"MXBlockA": 0, "MXBlockB": 0})
    assert DCP_THICK_GATE_SUPPORTED[DCP_THICK_GATE_TEXT](scaleLess) == 1


@pytest.mark.parametrize("name", sorted(TDM_GROUPS))
@pytest.mark.parametrize("pgrA,pgrB,shape", PAIRS)
def test_the_token_pass_predicate_names_exactly_the_tokens_mechanism(
        name, pgrA, pgrB, shape, monkeypatch):
    monkeypatch.setattr(TF, "tdmGrouping", lambda _s: TDM_GROUPS[name])
    assert dcpThickGateFromTokenPasses(ks(pgrA=pgrA, pgrB=pgrB)) is (
        shape == "divergent" and ROW_SEPARATES_AB[name])


MARKER = "DcpEarlyFillA"          # ks() is a 2/1 pair, so A is the thick side


# ks() carries MX scales on both tensors, so its shared grouping writes two
# descriptor sets per fill and the pass relaxes to 2.
TEXT_RELAXED = DCP_THICK_GATE_SUPPORTED[DCP_THICK_GATE_TEXT](ks())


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


CLONE = "InitCIterWmma_label_DcpEarlyFillAEnd_0"


MAIN = "DcpEarlyFillAEnd"


TAIL = "InitCIterWmma_target_0"


PER_SITE = (                                       # gfx1250
    site(CLONE, GATE, READS, MATH, ["s_branch label_%s:" % TAIL]),
    ["label_LoopBeginL:"] + FILL,
    site(MAIN, GATE, READS, MATH),
)


MERGED = (                                         # gfx1250-strict
    site(CLONE, MATH, ["s_branch label_%s" % TAIL]),
    ["label_LoopBeginL:"] + FILL,
    site(MAIN, MATH),
    ["label_%s:" % TAIL] + GATE + READS,
)


THREE_SITE = (                       # 33 of 72 in the shipped gfx1250 corpus
    site(CLONE, GATE, READS),
    site(MAIN, MATH),                # no gate of its own, and always accepted
    site(MAIN + "_1", GATE, READS),
)


def uncovered(schedule, relaxed=TEXT_RELAXED):
    """Sites still uncovered after retagging, matching _dcpRelaxThickTextGate (accept already-strong gates)."""
    lines = asm(*schedule).splitlines(keepends=True)
    accepted = set()
    for n, line in enumerate(lines):
        gate = DP.DCP_TENSORCNT_RE.match(line)
        if gate is None:
            continue
        if int(gate.group(1)) == 0:
            lines[n] = re.sub(r"^(s_wait_tensorcnt\s+)0(\s|$)",
                              r"\g<1>%d\2" % relaxed, line)
            accepted.add(n)
        elif int(gate.group(1)) <= relaxed:
            accepted.add(n)
    return DP.dcpThickGateUncoveredSites(lines, MARKER, relaxed, accepted)


@pytest.mark.parametrize("why,schedule", [("per-site", PER_SITE),
                                          ("merged", MERGED),
                                          ("three-site", THREE_SITE)])
def test_every_schedule_the_compiler_emits_is_covered(why, schedule):
    assert uncovered(schedule) == []


def test_reads_ahead_of_the_gate_are_refused():
    bad = (site(CLONE, READS, GATE),)
    assert [why.split(" at line")[0] for _, why in uncovered(bad)] == [
        "reaches ds_load_b128"]


def test_a_gate_weaker_than_the_relaxation_is_refused():
    weak = "s_wait_tensorcnt %d" % (TEXT_RELAXED + 1)
    foreign = (site(CLONE, [weak], READS),)
    assert [why.split(" at line")[0] for _, why in uncovered(foreign)] == [
        "first gate is %s" % weak]


def test_a_gate_already_stronger_than_the_relaxation_is_accepted():
    strong = (site(CLONE, ["s_wait_tensorcnt %d" % (TEXT_RELAXED - 1)], READS),)
    assert uncovered(strong) == []


def test_a_site_is_not_judged_by_a_gate_in_the_next_fill_region():
    weak = "s_wait_tensorcnt %d" % (TEXT_RELAXED + 1)
    schedule = (site(MAIN, MATH),
                site(MAIN + "_1", [weak], READS))
    assert [why.split(" at line")[0] for _, why in uncovered(schedule)] == [
        "first gate is %s" % weak]


def test_a_header_copy_with_nothing_below_it_is_covered_vacuously():
    assert uncovered((site(CLONE, GATE, READS), site(MAIN, MATH))) == []


def test_no_fill_label_at_all_is_refused():
    assert [why for _, why in uncovered((["label_LoopBeginL:"] + FILL,))] == [
        "no DcpEarlyFillA label was emitted at all"]


def test_acceptance_does_not_depend_on_how_many_waits_were_retagged():
    """PER_SITE retags two waits, MERGED one; both must be accepted."""
    from tensilelite.KernelWriter import KernelWriter

    solution = ks()
    gate = decoupledThickGateRelaxation(solution)
    assert gate.mechanism == DCP_THICK_GATE_TEXT
    relaxed = "s_wait_tensorcnt %d" % gate.tensorcnt

    perSite = KernelWriter._dcpRelaxThickTextGate(None, solution, asm(*PER_SITE))
    merged = KernelWriter._dcpRelaxThickTextGate(None, solution, asm(*MERGED))

    assert (perSite.count(relaxed), merged.count(relaxed)) == (2, 1)
    assert "s_wait_tensorcnt 0" not in perSite + merged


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
        GlobalSplitU=0, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1))
    assert sol.get("Valid") is False, out
    assert "persistent tail cannot normalize LDS to buffer 0" in out, out


def test_auto_pair_ranking_keeps_the_single_buffered_side_off_the_cluster_axes():
    assert pgrAutoPairRanking(2, _postConversionState(ClusterDim=[2, 1]), _F8F4) == [(2, 2), (1, 2)]
    assert pgrAutoPairRanking(2, _postConversionState(ClusterDim=[1, 2]), _F8F4) == [(2, 2), (2, 1)]
    assert pgrAutoPairRanking(2, _postConversionState(ClusterDim=[2, 2]), _F8F4) == [(2, 2)]
    held = _postConversionState(PrefetchGlobalReadA=-1, PrefetchGlobalReadB=1, ClusterDim=[2, 1])
    assert "has no cluster peers" in resolvePrefetchGlobalReadSpecialValues(held)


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


@pytest.mark.parametrize("tdmFuse", [0, 1])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_schedule_iter_alg_3_refuses_a_divergent_pair_over_the_fill_placement(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse,
                       ScheduleIterAlg=3, PrefetchGlobalRead=max(pgrA, pgrB),
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is False, out
    # SIA=4 remaps; 3 keeps _ScheduleIterAlg=3, so the fill never reaches the header.
    assert sol["_ScheduleIterAlg"] == 3, sol["_ScheduleIterAlg"]
    assert sol["_StinkyTofuOptLevel"] == 0, sol["_StinkyTofuOptLevel"]
    assert "need a single-buffered fill slot" in out, out
    assert "use ScheduleIterAlg=0 or 4" in out, out
    assert "no complete fill group to re-slot" in out, out


@pytest.mark.parametrize("scheduleIterAlg", [0, 3, 4])
@pytest.mark.parametrize("tdmFuse", [0, 1])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_the_relaxed_gate_and_its_side_order_across_every_schedule_iter_alg(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, scheduleIterAlg, tdmFuse,
        pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse,
                       ScheduleIterAlg=scheduleIterAlg,
                       PrefetchGlobalRead=max(pgrA, pgrB),
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)

    if sol.get("Valid") is not True:
        if scheduleIterAlg == 3:
            assert "no complete fill group to re-slot" in out, out
        else:
            # SIA=0 on a grouping that shares one descriptor set: the text
            # mechanism rewrites emitted instructions in a level 3 pass.
            assert "which needs _StinkyTofuOptLevel=3" in out, out
        return

    gate = decoupledThickGateRelaxation(sol)
    assert gate is not None, "a divergent pair that derives Valid owes a relaxation"
    errs, asm = _emitDerived(sol, assembler)
    warnings = [line for line in capsys.readouterr().out.splitlines()
                if "WARNING" in line]
    assert errs == [0] and asm, (errs, len(asm))
    assert not warnings, warnings[-1]

    fills, gates = _dcpEmittedFillsAndGates(asm)
    thick = tdmWaveIssueOrder(sol, "A", "B")[0]
    assert fills, "a divergent pair emitted no Dcp fill label at all"
    assert fills[0][2] == thick, (
        "Henry's order wants %s filled first; the first label emitted is %s"
        % (thick, fills[0][1]))

    below = [(line, count) for line, count in gates if line > fills[0][0]]
    assert below, "no s_wait_tensorcnt anywhere below %s" % fills[0][1]
    assert below[0][1] == gate.tensorcnt, (
        "%s at ScheduleIterAlg=%d (_StinkyTofuOptLevel=%s): the first gate below "
        "%s is s_wait_tensorcnt %d, not the relaxed %d that "
        "decoupledThickGateRelaxation promised. Every gate: %s"
        % (thick, scheduleIterAlg, sol.get("_StinkyTofuOptLevel"), fills[0][1],
           below[0][1], gate.tensorcnt, [c for _, c in gates]))


@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_the_schedule_iter_alg_3_refusal_is_correctness_not_conservatism(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, pgrA, pgrB):
    solutionModule = _dcpSolutionModule()
    real = solutionModule.divergentPairUnsupportedReason

    def withoutScheduleIterAlgTerm(ks):
        saved = ks["_ScheduleIterAlg"]
        ks["_ScheduleIterAlg"] = 0
        try:
            return real(ks)
        finally:
            ks["_ScheduleIterAlg"] = saved

    monkeypatch.setattr(solutionModule, "divergentPairUnsupportedReason",
                        withoutScheduleIterAlgTerm)

    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=1,
                       ScheduleIterAlg=3, PrefetchGlobalRead=max(pgrA, pgrB),
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True, (
        "expected Valid after masking the ScheduleIterAlg term, got: %s" % out)
    assert sol["_ScheduleIterAlg"] == 3, sol["_ScheduleIterAlg"]

    with pytest.raises(AssertionError,
                       match="fill group to re-slot carries no tensor_load_to_lds"):
        _emitDerived(sol, assembler)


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
    if numWaves == 1:
        expected = None
    elif fuse == 1 and mx == "both":
        expected = ("globalReadIncrement%s" % thin,)
    elif fuse in (1, 2, 3) and mx == "none" or fuse in (2, 3) and mx == "both":
        expected = ("globalReadIncrementA", "globalReadIncrementB")
    else:
        expected = None
    assert DP.dcpLateFillIncrements(state, thin) == expected


_DCP_HALFPLR_MASK_RE = re.compile(r"^\s*s_cmov_b32\s+s\[sgpr\w*(?:Group0\+0|Incs\w*)\],\s*0(?:\s|$)")
_DCP_MX_HALFPLR_MI = [16, 16, 128, 1, 1, 2, 4, 2, 2]


@contextmanager
def _stinkyTofuInputs():
    """The text of every module handed to StinkyTofu inside the block, as TensileLite emitted it."""
    import rocisa
    original, texts = rocisa.toStinkyTofuModule, []

    def recorded(body, *args, **kwargs):
        texts.append(str(body))
        return original(body, *args, **kwargs)

    rocisa.toStinkyTofuModule = recorded
    try:
        yield texts
    finally:
        rocisa.toStinkyTofuModule = original


def _dcpMasksAfterTheEarlyFill(text):
    """(main-loop HalfPLR last-iteration masks placed after their iteration's early fill set, mask count).

    The main loop splits into its unrolled iterations at label_LoopBeginL and at each exit branch to
    label_LoopEndL. A mask that leads the early fill set comes before the iteration's closing
    DcpEarlyFill label, ahead of the set's own LDS sync and load; one left in the late fill comes after it.
    """
    late, count, filled = [], 0, None
    for i, line in enumerate(text.splitlines()):
        if line.startswith("label_LoopBeginL:") or re.match(r"\s*s_cbranch_scc[01]\s+label_LoopEndL\b", line):
            filled = False
        elif line.startswith("label_LoopEndL:"):
            filled = None
        elif filled is not None and "DcpEarlyFill" in line and line.rstrip().endswith(":"):
            filled = True
        elif filled is not None and _DCP_HALFPLR_MASK_RE.match(line):
            count += 1
            if filled:
                late.append((i, line.strip()))
    return late, count


def _dcpDivergentAsm(gfx1250_iim, assembler, capsys, tdmFuse, scaleLess, pgrA, pgrB, halfPlr):
    if scaleLess:
        overrides = _scaleLessDivergent(pgrA, pgrB)
    else:
        overrides = dict(MatrixInstruction=list(_DCP_MX_HALFPLR_MI), LDSTrInst=False,
                         PrefetchGlobalRead=max(pgrA, pgrB),
                         PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    overrides.update(TDMFuse=tdmFuse, HalfPLR=halfPlr)
    sol, out = _derive(gfx1250_iim, assembler, capsys, **overrides)
    assert sol.get("Valid") is True, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs and all(err == 0 for err in errs), errs
    return asm


@pytest.mark.parametrize("tdmFuse, scaleLess, halfPlr", [
    (1, False, 1), (1, False, 2), (1, False, 3), (1, True, 1), (2, True, 2), (3, True, 3)])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_divergent_halfplr_masks_lead_the_early_fill_set(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, scaleLess, halfPlr, pgrA, pgrB):
    """Checked on the module TensileLite hands to StinkyTofu, which reschedules within blocks and
    copies loop iterations."""
    with _stinkyTofuInputs() as texts:
        _dcpDivergentAsm(gfx1250_iim, assembler, capsys, tdmFuse, scaleLess, pgrA, pgrB, halfPlr)
    assert texts
    for text in texts:
        late, count = _dcpMasksAfterTheEarlyFill(text)
        assert count, "the HalfPLR kernel emitted no last-iteration mask in its main loop"
        assert not late, late


@pytest.mark.parametrize("tdmFuse", [1, 2, 3])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_scale_less_divergent_pair_moves_its_thin_set_instead_of_splitting_by_parity(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB):
    asm = _dcpDivergentAsm(gfx1250_iim, assembler, capsys, tdmFuse, True, pgrA, pgrB, 0)
    labels = [line.strip() for line in asm.splitlines() if line.rstrip().endswith(":")]
    assert any("DcpEarlyFill" in label for label in labels), "no early fill set was emitted"
    assert not any("DcpLateFill" in label for label in labels), \
        "the fill group was split by wave parity"


_UNSCALED = {"MacDataTypeB": "F8", "MXBlockA": 0, "MXBlockB": 0}


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _HANDSHAKE_PAIRS)
@pytest.mark.parametrize("tdmFuse", [1, 2, 3])
def test_unscaled_divergent_pair_takes_the_handshake_on_its_every_wave_sets(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, thin):
    # Without MX scales TDMFuse 1-3 give A and B a set each on every wave.
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, ProblemType=_UNSCALED)
    assert sol.get("Valid") is True, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs
    assert dcpClusterHandshakeViolations(asm, thin, DP.dcpThinSet(sol)) == []
    _, lines, sig, wait = _handshakeLines(asm)
    late = [line for line in lines[sig:wait] if line.startswith("tensor_load_to_lds")]
    assert late and all("tdm%sGroup0" % thin in line for line in late), late


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _HANDSHAKE_PAIRS)
@pytest.mark.parametrize("unscaled", ["MXBlockA", "MXBlockB"])
@pytest.mark.parametrize("tdmFuse", [0, 1, 2, 3])
def test_one_sided_mx_divergent_pair_stays_rejected_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, unscaled, pgrA, pgrB, clusterDim, thin):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB,
                       ProblemType={"MacDataTypeB": "F8", unscaled: 0})
    assert sol.get("Valid") is not True
    assert "are not implemented at a divergent decoupled pair" in out, out


@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
@pytest.mark.parametrize("unscaled", ["MXBlockA", "MXBlockB"])
@pytest.mark.parametrize("tdmFuse", [0, 1, 2, 3])
def test_one_sided_mx_divergent_pair_stays_rejected_without_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, unscaled, pgrA, pgrB):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB, ProblemType={"MacDataTypeB": "F8", unscaled: 0})
    assert sol.get("Valid") is not True
    assert "are not implemented at a divergent decoupled pair" in out, out


# Under a cluster only the single-buffered side's HalfPLR (A bit 0, B bit 1) passes the cluster rules.
_BOTH_SCALE_HALFPLR = (
    [(fuse, pgrA, pgrB, [1, 1], halfPLR) for fuse in (2, 3) for pgrA, pgrB, _, _ in _HANDSHAKE_PAIRS
     for halfPLR in (1, 2, 3)]
    + [(fuse, pgrA, pgrB, clusterDim, 1 if thin == "A" else 2) for fuse in (2, 3)
       for pgrA, pgrB, clusterDim, thin in _HANDSHAKE_PAIRS if not (thin == "A" and fuse == 3)])


@pytest.mark.parametrize("tdmFuse, pgrA, pgrB, clusterDim, halfPLR", _BOTH_SCALE_HALFPLR)
def test_both_scale_divergent_pair_rejects_every_halfplr_at_tdmfuse_2_and_3(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, halfPLR):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       HalfPLR=halfPLR, InitCIterWmma=1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is not True
    assert ("TDMFuse=%d with MX scales on both tensors is not implemented with HalfPLR=%d at a divergent "
            "decoupled pair" % (tdmFuse, halfPLR)) in out, out


@pytest.mark.parametrize("tdmFuse, pgrA, pgrB, clusterDim, clause", [
    (3, 1, 2, [2, 1], "at TDMFuse=3 MXSA rides the double-buffered B's descriptor set"),
    (3, 1, 2, [4, 1], "at TDMFuse=3 MXSA rides the double-buffered B's descriptor set"),
    (2, 1, 2, [1, 4], "the single-buffered A cannot have cluster peers"),
    (1, 2, 1, [4, 1], "the single-buffered B cannot have cluster peers"),
    (3, 2, 1, [2, 2], "the single-buffered B cannot have cluster peers"),
])
def test_solution_rejects_these_divergent_clusters(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, clause):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is not True
    assert clause in out, out


# Without MX scales TDMFuse 2/3 open HalfPLR: any value at [1,1], the single-buffered side's under a cluster.
_UNSCALED_HALFPLR = (
    [(fuse, pgrA, pgrB, [1, 1], thin, halfPLR) for fuse in (2, 3) for pgrA, pgrB, _, thin in _HANDSHAKE_PAIRS
     for halfPLR in (1, 2, 3)]
    + [(fuse, pgrA, pgrB, clusterDim, thin, 1 if thin == "A" else 2) for fuse in (2, 3)
       for pgrA, pgrB, clusterDim, thin in _HANDSHAKE_PAIRS])


@pytest.mark.parametrize("tdmFuse, pgrA, pgrB, clusterDim, thin, halfPLR", _UNSCALED_HALFPLR)
def test_unscaled_divergent_pair_opens_halfplr_at_tdmfuse_2_and_3(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, thin, halfPLR):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       HalfPLR=halfPLR, InitCIterWmma=1, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB,
                       ProblemType=_UNSCALED)
    assert sol.get("Valid") is True, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, errs
    assert _halfPlrUnmasked(asm) == [] and _halfPlrUnmasked(_withoutLoopMasks(asm))
    if clusterDim != [1, 1]:
        assert dcpClusterHandshakeViolations(asm, thin, DP.dcpThinSet(sol)) == []


@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _HANDSHAKE_PAIRS)
@pytest.mark.parametrize("tdmFuse", [2, 3])
def test_unscaled_divergent_pair_rejects_halving_the_double_buffered_side_under_a_cluster(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, pgrA, pgrB, clusterDim, thin):
    thick = "B" if thin == "A" else "A"
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       HalfPLR=2 if thick == "B" else 1, InitCIterWmma=1, PrefetchGlobalReadA=pgrA,
                       PrefetchGlobalReadB=pgrB, ProblemType=_UNSCALED)
    assert sol.get("Valid") is not True
    assert "halves the double-buffered %s" % thick in out, out


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _HANDSHAKE_PAIRS)
@pytest.mark.parametrize("tdmFuse", [0, 2])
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
    if clustered:
        assert dcpClusterHandshakeViolations(asm, thin, DP.dcpThinSet(sol)) == []


@pytest.mark.parametrize("tdmFuse", [0, 1])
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
    expected = None
    if clusterDim != [1, 1] and thin == "A" and tdmFuse == 3:
        expected = "at TDMFuse=3 MXSA rides the double-buffered B's descriptor set"
    elif clusterDim != [1, 1] and thin == "B" and scheduleIterAlg == 4:
        expected = "on 2 waves at TDMFuse=%d with MX scales on both tensors" % tdmFuse
    if expected:
        assert sol.get("Valid") is not True and expected in out, out
        return
    assert sol.get("Valid") is True and sol["NumWaves"] == 2, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    if clusterDim != [1, 1]:
        assert dcpClusterHandshakeViolations(asm, thin, DP.dcpThinSet(sol)) == []
    _assertStashedKernelAssembles(asm)


# With both scales TDMFuse 0 takes ScheduleIterAlg 4 only. Under a cluster HalfPLR at TDMFuse 1 needs
# InitCIterWmma 1 and may halve only the single-buffered side.
_TWO_WAVE_ARMS = [(0, 4), (1, 0), (1, 4)]


@pytest.mark.parametrize("halfPLR, initCIterWmma", list(itertools.product([0, 1, 2, 3], [0, 1])))
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _TWO_WAVE_PAIRS)
@pytest.mark.parametrize("tdmFuse, scheduleIterAlg", _TWO_WAVE_ARMS)
def test_two_wave_both_scale_divergent_pair_emits_its_handshake_at_tdmfuse_0_and_1(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, tdmFuse, scheduleIterAlg, pgrA, pgrB, clusterDim, thin,
        halfPLR, initCIterWmma):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=[16, 16, 128, 1, 1, 2, 4, 2, 1],
                       WorkGroup=[32, 2, 1], TDMFuse=tdmFuse, ClusterDim=clusterDim, ScheduleIterAlg=scheduleIterAlg,
                       HalfPLR=halfPLR, InitCIterWmma=initCIterWmma, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    thick, expected = "B" if thin == "A" else "A", None
    if clusterDim != [1, 1] and tdmFuse == 1 and halfPLR:
        if initCIterWmma != 1:
            expected = "HalfPLR=%d with InitCIterWmma=%d at TDMFuse=1" % (halfPLR, initCIterWmma)
        elif halfPLR & (1 if thick == "A" else 2):
            expected = "HalfPLR=%d halves the double-buffered %s" % (halfPLR, thick)
    if expected:
        assert sol.get("Valid") is not True and expected in out, out
        return
    assert sol.get("Valid") is True and sol["NumWaves"] == 2, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    if clusterDim != [1, 1]:
        assert dcpClusterHandshakeViolations(asm, thin, DP.dcpThinSet(sol)) == []
    if halfPLR:
        assert _halfPlrUnmasked(asm) == [] and _halfPlrUnmasked(_withoutLoopMasks(asm))


@pytest.mark.parametrize("depthU", [512, 1024])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin, tdmFuse",
                         [(1, 2, [2, 1], "A", 2), (1, 2, [4, 1], "A", 2), (2, 1, [1, 2], "B", 1), (2, 1, [1, 4], "B", 0)])
def test_two_wave_both_scale_divergent_pair_emits_its_handshake_at_a_deeper_depthu(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, tdmFuse, depthU):
    sol, out = _derive(gfx1250_iim, assembler, capsys, MatrixInstruction=[16, 16, 128, 1, 1, 2, 4, 2, 1],
                       WorkGroup=[32, 2, 1], DepthU=depthU, TDMFuse=tdmFuse, ClusterDim=clusterDim,
                       ScheduleIterAlg=4, PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert sol.get("Valid") is True and sol["NumWaves"] == 2, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    assert dcpClusterHandshakeViolations(asm, thin, DP.dcpThinSet(sol)) == []
    if tdmFuse >= 2:
        _assertStashedKernelAssembles(asm)


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("pgrA, pgrB, clusterDim, thin", _HANDSHAKE_PAIRS)
def test_unscaled_divergent_pair_opens_at_tdmfuse_0(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, clusterDim, thin, clustered):
    sol, out = _derive(gfx1250_iim, assembler, capsys, TDMFuse=0, ClusterDim=clusterDim if clustered else [1, 1],
                       PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB, ProblemType=_UNSCALED)
    assert sol.get("Valid") is True, out
    errs, asm = _emitDerived(sol, assembler)
    assert errs == [0] and asm, (errs, capsys.readouterr().out[-3000:])
    if clustered:
        assert dcpClusterHandshakeViolations(asm, thin, DP.dcpThinSet(sol)) == []


# Tiles on which only one divergent pair fits LDS: A single-buffered on 256x128, B on 128x256.
_AUTO_CLUSTER_WITNESSES = [([16, 16, 32, 1, 1, 8, 4, 2, 2], (1, 2), [2, 1], [1, 2]),
                           ([16, 16, 32, 1, 1, 4, 8, 2, 2], (2, 1), [1, 2], [2, 1])]


@pytest.mark.parametrize("mi, pair, free, peered", _AUTO_CLUSTER_WITNESSES)
def test_solution_auto_keeps_either_single_buffered_side_off_the_cluster_axes(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, mi, pair, free, peered):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
        MatrixInstruction=mi, ClusterDim=free, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1))
    assert sol.get("Valid") is True, out
    assert (sol["PrefetchGlobalReadA"], sol["PrefetchGlobalReadB"]) == pair, out
    for clusterDim in (peered, [2, 2]):
        sol, out = _derive(gfx1250_iim, assembler, capsys, **_bbsWitness(
            MatrixInstruction=mi, ClusterDim=clusterDim, PrefetchGlobalReadA=-1, PrefetchGlobalReadB=-1))
        assert sol.get("Valid") is False, out
        assert ("ClusterDim %s limits auto to pairs whose single-buffered tensor has no cluster peers"
                % clusterDim) in out, out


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


# On 2 waves MXSB shares wave 1 with MXSA and issues through a stash after its set's load (A's set at TDMFuse 2, B's
# at 3) into the set owner's LDS side, so it carries that load's token: with another side's or another stage's token
# the wait ahead of its first read can miss it.
@pytest.mark.parametrize("initCIterWmma", [0, 1])
@pytest.mark.parametrize("tdmFuse", [2, 3])
@pytest.mark.parametrize("pgrA, pgrB", [(1, 2), (2, 1)])
def test_stashed_scale_load_carries_the_token_of_its_lds_side(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, tdmFuse, initCIterWmma):
    asm = _stashedScaleAsm(gfx1250_iim, assembler, capsys, TDMFuse=tdmFuse, InitCIterWmma=initCIterWmma,
                           PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    _assertStashedLoadTokens(asm, tdmFuse)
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
# TDMFuse 2/3 with ScheduleIterAlg 0 ([1,Ck]); with the cluster handshake in the kernel the same token rules hold.
# Around each stashed MXSB load its set's Group1 trades the resident MXSA's multicast mask for MXSB's, and a scale
# riding the single-buffered set has none.
@pytest.mark.parametrize("initCIterWmma", [0, 1])
@pytest.mark.parametrize("pgrA, pgrB, tdmFuse, clusterDim, scheduleIterAlg, maskXors", [
    (1, 2, 2, [2, 1], 4, [("tdmAGroup1", "MulticastMaskA")]),
    (2, 1, 2, [1, 2], 0, [("tdmAGroup1", "MulticastMaskA"), ("tdmAGroup1", "MulticastMaskB")]),
    (2, 1, 3, [1, 2], 0, [("tdmBGroup1", "MulticastMaskB")])])
def test_stashed_scale_load_under_a_1d_cluster_carries_the_token_of_its_lds_side(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, pgrA, pgrB, tdmFuse, clusterDim, scheduleIterAlg, maskXors,
        initCIterWmma):
    asm = _stashedScaleAsm(gfx1250_iim, assembler, capsys, ClusterDim=clusterDim, TDMFuse=tdmFuse,
                           ScheduleIterAlg=scheduleIterAlg, InitCIterWmma=initCIterWmma,
                           PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB)
    assert "s_barrier_wait -3" in [line.split("//")[0].strip() for line in asm.splitlines()]
    _assertStashedLoadTokens(asm, tdmFuse)
    xors = _stashedMaskXors(asm)
    assert xors and all(x == maskXors for x in xors), xors
    _assertStashedKernelAssembles(asm)
