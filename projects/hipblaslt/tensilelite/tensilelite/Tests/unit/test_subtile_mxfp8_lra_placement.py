# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Placement of the LDS read-address setup of the MXFP8 subtile kernels.

The setup is only needed after the first wait, so the preloop issues it in the shadow
of the prefetch loads.  It is built there, once the tile registers are allocated,
because scratch taken earlier would be reused by tiles whose loads are in flight.
"""

import re
from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
from test_subtile_unschedulable_kernel import _codegenResult, restoreGlobals  # noqa: F401
from test_subtile_vmcnt_wait import _HOIST_EPILOGUE, _MI, _PARAMS

pytestmark = pytest.mark.unit

_LR_BLOCK = "/* LR Offset Calculation for Subtile Based Tiling */"
_SCALE_BLOCK = "/* LR Offset Calculation for Scale Tensors */"
_TAIL_TEST = re.compile(r"^s_cmp_eq_u32 s\[sgprLoopCounterL\], 0")
_DTV_LOAD = re.compile(r"^buffer_load_dwordx4 v\[(\d+):(\d+)\],")
_VALU_DST = re.compile(r"^v_\w+ v(\d+)\b")
_HOIST_LOAD = re.compile(r"^buffer_load\w* v(?:(\d+)|\[(\d+):(\d+)\]),")


def lineIndex(lines, predicate, start=0):
    return next(i for i in range(start, len(lines)) if predicate(lines[i]))


def generate(pgr, hasTail, epilogue=False):
    params = dict(_PARAMS, PrefetchGlobalRead=pgr, AssertSummationElementMultiple=128 if hasTail else 256)
    problemType = {"SwizzleTensorA": True}
    if epilogue:
        params.update(StreamK=3, StreamKForceDPOnly=1, GlobalSplitU=0, GlobalSplitUAlgorithm="MultipleBuffer")
        problemType.update(_HOIST_EPILOGUE)
    result = _codegenResult(_MI, [32, 4, 1], problemType, params)
    assert result.err == 0
    return result.src.splitlines()


def setupEnd(lines, start, hasTail):
    """The tail test when a tail loop exists, else the first wait that follows the setup."""
    if hasTail:
        return lineIndex(lines, _TAIL_TEST.match, start)
    return lineIndex(lines, lambda line: line.startswith("s_waitcnt vmcnt"), start)


@pytest.mark.usefixtures("restoreGlobals")
@pytest.mark.parametrize("pgr, hasTail, epilogue", [(1, True, False), (3, True, False), (3, True, True),
                                                    (1, False, False), (3, False, False)])
def test_lra_setup_follows_the_first_prefetch_load_and_precedes_the_tail_test(
        pgr, hasTail, epilogue):
    lines = generate(pgr, hasTail, epilogue)
    firstLoad = lineIndex(lines, lambda line: line.startswith("buffer_load"))
    lrBlock = lineIndex(lines, lambda line: line == _LR_BLOCK)
    scaleBlock = lineIndex(lines, lambda line: line == _SCALE_BLOCK)
    end = setupEnd(lines, scaleBlock, hasTail)
    assert firstLoad < lrBlock < scaleBlock < end
    assert lines.count(_LR_BLOCK) == 1 and lines.count(_SCALE_BLOCK) == 1
    if epilogue:
        assert lrBlock < lineIndex(lines, lambda line: "Hoisted epilogue loads" in line) < end


@pytest.mark.parametrize("pgr, hasTail", [(1, True), (3, True), (1, False), (3, False)])
@pytest.mark.usefixtures("restoreGlobals")
def test_lra_setup_scratch_avoids_the_registers_of_the_inflight_direct_to_vgpr_loads(pgr, hasTail):
    lines = generate(pgr, hasTail)
    lrBlock = lineIndex(lines, lambda line: line == _LR_BLOCK)
    end = setupEnd(lines, lineIndex(lines, lambda line: line == _SCALE_BLOCK), hasTail)
    inflight = set()
    for line in lines[:lrBlock]:
        if match := _DTV_LOAD.match(line):
            inflight.update(range(int(match[1]), int(match[2]) + 1))
    assert inflight
    written = {int(match[1]) for line in lines[lrBlock:end] if (match := _VALU_DST.match(line))}
    assert written and not written & inflight


@pytest.mark.usefixtures("restoreGlobals")
def test_lra_setup_scratch_avoids_the_registers_of_the_hoisted_epilogue_loads():
    lines = generate(3, True, epilogue=True)
    lrBlock = lineIndex(lines, lambda line: line == _LR_BLOCK)
    hoist = lineIndex(lines, lambda line: "Hoisted epilogue loads" in line)
    end = lineIndex(lines, _TAIL_TEST.match, hoist)
    hoisted = set()
    for line in lines[hoist:end]:
        if match := _HOIST_LOAD.match(line):
            hoisted.update(range(int(match[2] or match[1]), int(match[3] or match[1]) + 1))
    assert hoisted
    written = {int(match[1]) for line in lines[lrBlock:hoist] if (match := _VALU_DST.match(line))}
    assert written and not written & hoisted


def _tile(base):
    return SimpleNamespace(regList=SimpleNamespace(indices=[base, base + 1]))


class _RecordingPool:
    def __init__(self, events):
        self.events = events

    def addFromCheckOut(self, base):
        self.events.append(("add", base))

    def removeFromCheckOut(self, base):
        self.events.append(("remove", base))


def lraStub():
    return SimpleNamespace(vgprTilesA=[_tile(10), _tile(20)], vgprTilesB=[_tile(30)],
                           vgprTilesSA=[_tile(40)], vgprTilesSB=[_tile(50)])


def lraWriter(events, directA):
    states = SimpleNamespace(a=SimpleNamespace(tileInfo=SimpleNamespace(isDirectToVgpr=directA)))
    return SimpleNamespace(states=states, vgprPool=_RecordingPool(events))


@pytest.mark.parametrize("directA, lent", [(False, [30, 40, 50, 10, 20]), (True, [30, 40, 50])])
def test_build_lra_on_idle_tiles_lends_the_tiles_only_while_building(directA, lent):
    events = []
    inBuilder = []

    def buildLra():
        inBuilder.extend(events)
        return "module"

    result = LogicalScheduler._buildLraOnIdleTiles(lraStub(), lraWriter(events, directA), buildLra)
    assert result == "module"
    assert inBuilder == [("add", base) for base in lent]
    assert events[len(lent):] == [("remove", base) for base in reversed(lent)]


def test_build_lra_on_idle_tiles_removes_the_tiles_when_the_builder_raises():
    events = []

    def buildLra():
        raise RuntimeError("builder failed")

    with pytest.raises(RuntimeError, match="builder failed"):
        LogicalScheduler._buildLraOnIdleTiles(lraStub(), lraWriter(events, False), buildLra)
    adds = [event for event in events if event[0] == "add"]
    assert len(adds) == 5
    assert events == adds + [("remove", base) for _, base in reversed(adds)]


@pytest.mark.usefixtures("restoreGlobals")
def test_lra_setup_is_not_jumped_over_by_the_nll_route_that_skips_mt1():
    # K == DepthU takes the NLL route, which branches over the MT1 prefetch straight to the first wait and
    # the first local reads; the setup has to sit ahead of that branch.
    params = dict(DepthU=128, PrefetchGlobalRead=2, PrefetchLocalRead=1, DirectToLds=1, ScheduleIterAlg=3,
                  TransposeLDS=1, StreamK=0, StaggerU=0, InnerUnroll=1, AssertSummationElementMultiple=128,
                  AssertFree0ElementMultiple=16)
    result = _codegenResult([16, 16, 128, 1, 1, 4, 4, 2, 2], [32, 4, 1], {"SwizzleTensorA": True}, params)
    assert result.err == 0
    lines = result.src.splitlines()
    lrBlock = lineIndex(lines, lambda line: line == _LR_BLOCK)
    skip = lineIndex(lines, lambda line: line.startswith("s_cbranch_scc1 label_SubtilePreloopNoMT1"))
    assert lrBlock < skip
    firstRead = lineIndex(lines, lambda line: line.startswith("ds_read"))
    branches = [i for i in range(lineIndex(lines, lambda line: line.startswith("buffer_load")), firstRead)
                if lines[i].startswith("s_cbranch")]
    assert branches and all(lrBlock < i for i in branches)
