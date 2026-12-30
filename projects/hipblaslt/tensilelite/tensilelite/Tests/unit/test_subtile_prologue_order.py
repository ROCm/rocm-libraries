# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Order of the gfx950 MXFP8 subtile prologue: the scale set-up trails the stage-0 A/B loads.

A persistent static-grid kernel that prefetches issues the scale SRDs, the group span, the scale
GR offsets, the scale LDS write bases and the NextTile advance after the stage-0 A and B global
reads and before the stage-0 scale reads.  A K < DepthU launch still needs that set-up, so the
early skip branch enters at label_PreloopScaleSetup and a second test skips only the scale reads.
Every other configuration keeps the set-up in the prologue, ahead of the first load.
"""
import re
from types import SimpleNamespace

import pytest

import config_harness

from subtile_mxfp8_odd_test_helpers import DUAL_PERIOD, SINGLE_PERIOD, emit_solution, make_params
from tensilelite.SolutionStructs.Solution import Solution
from test_subtile_dtva_gate import dtvaParams

pytestmark = pytest.mark.unit

_MI = [16, 16, 128, 1, 1, 8, 8, 2, 2]
_MI_LSU = [16, 16, 128, 1, 1, 2, 2, 1, 1]
_PERSISTENT = dict(TileProcessingStrategy="DataParallel", WorkAssignment="StaticGrid")
_BLOCK = "scale prologue, issued in the shadow"
_SCALE_SETUP = "label_PreloopScaleSetup:"
_SCALE_SRDS = "global read addresses: addresses mxsa"
_FIRST_SCALE_LOAD = "Scale GR: MXSA"
_NEXT_TILE_ADVANCE = "s_add_u32 s[sgprNextTile], s[sgprNextTile], s[sgprPersistentGrid]"


def _solution(gfx950_iim, assembler, params):
    params.pop("StreamK", None)  # Conflicts with an explicit TileProcessingStrategy.
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol.get("Valid")
    return emit_solution(assembler, sol)


def _plain_params(gfx950_iim, path, **over):
    return make_params(gfx950_iim, _MI, path["depth_u"], path["PrefetchGlobalRead"],
                       PrefetchLocalRead=path["PrefetchLocalRead"], **over)


@pytest.fixture(scope="module")
def sources(gp_gfx950, gfx950_iim, assembler):
    def persistent(path):
        return _solution(gfx950_iim, assembler, _plain_params(gfx950_iim, path, **_PERSISTENT))

    return {
        "single": persistent(SINGLE_PERIOD),
        "dual": persistent(DUAL_PERIOD),
        "dtva": _solution(gfx950_iim, assembler, dtvaParams(gfx950_iim, **_PERSISTENT)),
        "dtva-tail": _solution(gfx950_iim, assembler, dtvaParams(
            gfx950_iim, AssertSummationElementMultiple=128, **_PERSISTENT)),
        "dtva-1020": _solution(gfx950_iim, assembler, dtvaParams(gfx950_iim, True, **_PERSISTENT)),
        "dtva-1020-tail": _solution(gfx950_iim, assembler, dtvaParams(
            gfx950_iim, True, AssertSummationElementMultiple=128, **_PERSISTENT)),
        # PGR3 persistent static-grid kernels are only valid with direct-to-VGPR A.
        "dtva-pgr3": _solution(gfx950_iim, assembler, dtvaParams(
            gfx950_iim, PrefetchGlobalRead=3, **_PERSISTENT)),
        "dtva-pgr3-tail": _solution(gfx950_iim, assembler, dtvaParams(
            gfx950_iim, PrefetchGlobalRead=3, AssertSummationElementMultiple=128, **_PERSISTENT)),
        "streamk": _solution(gfx950_iim, assembler, _plain_params(
            gfx950_iim, SINGLE_PERIOD, TileProcessingStrategy="StreamK", WorkAssignment="StaticGrid")),
        # LocalSplitU moves the K offsets that the deferred prologue would not yet have.
        "lsu": _solution(gfx950_iim, assembler, make_params(
            gfx950_iim, _MI_LSU, 512, 1, PrefetchLocalRead=1, WorkGroup=[16, 16, 2], LocalSplitU=2,
            **_PERSISTENT)),
        "ordinary": _solution(gfx950_iim, assembler, _plain_params(gfx950_iim, SINGLE_PERIOD)),
    }


_TAIL = ["single", "dual", "dtva-tail", "dtva-pgr3-tail", "dtva-1020-tail"]
# A kernel with no K tail (AssertSummationElementMultiple a multiple of DepthU) has no K < DepthU launch.
_NO_TAIL = ["dtva", "dtva-pgr3", "dtva-1020"]
_GATED = _TAIL + _NO_TAIL
_UNGATED = ["streamk", "lsu", "ordinary"]


def _lines(src):
    return src.splitlines()


def _first(lines, text, start=0):
    return next(i for i in range(start, len(lines)) if text in lines[i])


def _branches_to(lines, label, end):
    return [i for i in range(end) if lines[i].startswith("s_cbranch_scc1 %s" % label)]


def _loads(lines, srd, end):
    return [i for i in range(end) if lines[i].startswith("buffer_load") and "sgprSrd%s:" % srd in lines[i]]


def _positions(src):
    """Line numbers of the landmarks of the preloop, by operand."""
    lines = _lines(src)
    firstScale = _first(lines, _FIRST_SCALE_LOAD)
    # An early-load kernel (test_subtile_early_weight_loads) also issues the A loads in its prologue, ahead of the B
    # set-up by design; the order checked here is that of the preloop's own loads.
    preloop = next((i for i, line in enumerate(lines) if line.startswith("label_PreloopGenericWeightLoads:")), 0)
    return lines, dict(
        firstA=next(i for i in _loads(lines, "A", firstScale) if i >= preloop),
        lastB=_loads(lines, "B", firstScale)[-1],
        firstScale=firstScale,
        block=_first(lines, _BLOCK),
        srds=_first(lines, _SCALE_SRDS),
        span=_first(lines, "MXSA group span"))


@pytest.mark.parametrize("name", _GATED)
def test_scale_prologue_sits_between_the_ab_loads_and_the_scale_loads(sources, name):
    lines, at = _positions(sources[name])
    assert at["firstA"] < at["lastB"] < at["block"] < at["span"] < at["firstScale"]
    assert at["block"] < at["srds"] < at["firstScale"]
    # Nothing of B moved between the loads: the set-up trails every A and B load.
    assert _loads(lines, "A", at["firstScale"])[-1] < at["block"]


@pytest.mark.parametrize("name", _GATED)
def test_next_tile_advance_moves_with_the_scale_prologue(sources, name):
    lines, at = _positions(sources[name])
    advances = [i for i, line in enumerate(lines) if line.startswith(_NEXT_TILE_ADVANCE)]
    assert len(advances) == 1
    assert at["block"] < advances[0] < at["firstScale"]
    # The cursor still names the assigned tile when the tile is materialized, so only the advance moves.
    assert "s_cselect_b32 s[sgprNextTile]" in lines[advances[0] + 1]
    assert _first(lines, "Assigned output tile") < at["firstA"]


@pytest.mark.parametrize("name", _NO_TAIL)
def test_a_kernel_without_a_tail_has_no_k_below_depthu_branch(sources, name):
    assert "label_PreloopScaleSetup" not in sources[name]
    assert "label_SkipPreloopGR" not in sources[name]


@pytest.mark.parametrize("name", _TAIL)
def test_k_below_depthu_runs_the_prologue_and_skips_only_the_scale_loads(sources, name):
    lines, at = _positions(sources[name])
    preloop = _first(lines, "/* PRELOOP start */")
    early = _branches_to(lines, "label_PreloopScaleSetup", len(lines))
    assert len(early) == 1 and early[0] < preloop
    assert "s[sgprLoopCounterL], 0" in lines[early[0] - 1]
    # Nothing else jumps to the skip label before the scale prologue has run.
    assert lines.count(_SCALE_SETUP) == 1 and at["lastB"] < lines.index(_SCALE_SETUP) < at["block"]
    assert not _branches_to(lines, "label_SkipPreloopGR", at["block"])
    late = _branches_to(lines, "label_SkipPreloopGR", len(lines))[0]
    assert at["span"] < late < at["firstScale"]
    assert "s[sgprLoopCounterL], 0" in lines[late - 1]
    assert late < _first(lines, "label_SkipPreloopGR:")


@pytest.mark.parametrize("name", _GATED)
def test_the_moved_block_leaves_the_loop_counter_alone(sources, name):
    lines, at = _positions(sources[name])
    block = lines[at["block"]:at["firstScale"]]
    counterWrites = [line for line in block if re.match(r"\S+\s+s\[sgprLoopCounterL\](\s|,)", line)
                     and not line.startswith(("s_cmp", "s_cbranch"))]
    assert not counterWrites


@pytest.mark.parametrize("name", _GATED)
def test_ab_set_up_and_dtl_bases_stay_ahead_of_the_first_load(sources, name):
    lines, at = _positions(sources[name])
    for tc in "AB":
        srdTail = _first(lines, "s[sgprSrd%s+3]" % tc)
        assert _first(lines, "global read addresses: addresses %s" % tc.lower()) < srdTail < at["firstA"]
    # A direct-to-VGPR kernel has no LDS write base for A.
    firstDtl = next(i for i, line in enumerate(lines) if line.startswith("buffer_load") and " lds" in line.split("//")[0])
    for tc in "AB":
        base = "v_readfirstlane_b32 s[sgprLocalWriteBaseAddr%s]" % tc
        if any(base in line for line in lines):
            assert _first(lines, base) < firstDtl
    # The scale write bases are first read by the scale loads.
    assert at["block"] < _first(lines, "v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSA]") < at["firstScale"]


def _written_registers(line, kind):
    """Numbered registers of kind ('s' or 'v') that the instruction names as its destination."""
    match = re.match(r"\S+\s+%s(?:(\d+)|\[(\d+):(\d+)\])\s*," % kind, line)
    if not match:
        return set()
    low = int(match.group(2) or match.group(1))
    high = int(match.group(3) or match.group(1))
    return set(range(low, high + 1))


def _loaded_registers(line):
    """(destination vgprs, soffset sgpr) of a buffer load through the A SRD."""
    match = re.match(r"buffer_load\w+\s+v(?:(\d+)|\[(\d+):(\d+)\]),.*sgprSrdA:sgprSrdA\+3\],\s*s?(\d+|\w+)", line)
    low = int(match.group(2) or match.group(1))
    high = int(match.group(3) or match.group(1))
    return set(range(low, high + 1)), match.group(4)


@pytest.mark.parametrize("name", ["dtva", "dtva-pgr3", "dtva-1020"])
def test_direct_to_vgpr_a_state_survives_the_moved_temporaries(sources, name):
    lines, at = _positions(sources[name])
    offsets, inflight = set(), set()
    for i in _loads(lines, "A", at["firstScale"]):
        dst, soffset = _loaded_registers(lines[i])
        inflight |= dst
        if soffset.isdigit():
            offsets.add(int(soffset))
    assert offsets, "the A loads of a direct-to-VGPR kernel carry a K-window soffset"
    block = lines[at["block"]:at["firstScale"]]
    sgprWrites = set().union(*(_written_registers(line, "s") for line in block))
    vgprWrites = set().union(*(_written_registers(line, "v") for line in block))
    assert not sgprWrites & offsets
    assert not vgprWrites & inflight


@pytest.mark.parametrize("name", ["dtva-pgr3", "dtva-pgr3-tail"])
def test_pgr3_scale_state_precedes_the_stage_one_guard(sources, name):
    lines, at = _positions(sources[name])
    guard = _branches_to(lines, "label_SubtilePreloopNoMT1", len(lines))
    assert guard
    # The NLL and NGLL routes that jump over stages 1 and 2 still need the scale state.
    assert at["block"] < at["firstScale"] < guard[0]


@pytest.mark.parametrize("name", _UNGATED)
def test_other_configurations_keep_the_prologue_order(sources, name):
    src = sources[name]
    lines = _lines(src)
    firstA = _loads(lines, "A", len(lines))[0]
    assert "label_PreloopScaleSetup" not in src
    assert _first(lines, _SCALE_SRDS) < firstA
    assert _first(lines, "MXSA group span") < _first(lines, "/* PRELOOP start */")
    assert _branches_to(lines, "label_SkipPreloopGR", firstA)


def test_a_persistent_prologue_no_longer_holds_the_group_span(sources):
    lines = _lines(sources["single"])
    # The span is computed per tile now, inside the persistent loop.
    assert _first(lines, "label_PersistentLoopStart:") < _first(lines, "MXSA group span")


def test_an_ordinary_kernel_has_no_next_tile(sources):
    assert "sgprNextTile" not in sources["ordinary"]


@pytest.mark.parametrize("name", _GATED + _UNGATED)
def test_kernel_assembles(sources, name):
    config_harness.assert_assembles(sources[name], f"prologue_order_{name}")


def test_the_scale_prologue_splice_refuses_a_module_that_writes_the_loop_counter():
    from rocisa.code import Label, Module
    from rocisa.container import sgpr
    from rocisa.instruction import SMovB32
    from tensilelite.Components.Subtile.LogicalScheduler import EmittedModule, LogicalScheduler, _writesSgpr

    def moduleWriting(name):
        module = Module("scalePrologue")
        module.add(SMovB32(dst=sgpr(name), src=0))
        return module

    def emitted(moduleId, tensor):
        source = SimpleNamespace(kind="gr", tensor=tensor, mtIteration=0)
        return EmittedModule(moduleId=moduleId, source=source)

    assert _writesSgpr(moduleWriting("LoopCounterL"), "LoopCounterL")
    assert not _writesSgpr(moduleWriting("NextTile"), "LoopCounterL")
    emList = [emitted(0, "A"), emitted(1, "B"), emitted(2, "SA")]
    label = Label("scaleSetup", "")
    with pytest.raises(AssertionError, match="writes LoopCounterL"):
        LogicalScheduler._spliceScalePrologue(None, emList, moduleWriting("LoopCounterL"), label, label, True)
