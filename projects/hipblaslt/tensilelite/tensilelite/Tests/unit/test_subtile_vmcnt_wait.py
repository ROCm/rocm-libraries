# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Exact vmcnt waits and retire checks of the DirectToVgprA operand.

The resolver (SubtileVmcntWait) and the checks (ScheduleChecks) are pure, so they
run on synthetic bodies made of real rocisa instructions.  The counter model used
to judge them here is a third, independent one: it lists the loads in flight along
explicit run-order sequences and looks for the largest vmcnt that still retires the
producers.  An end-to-end test then holds the real generated kernels to the same model.
"""

import re
from types import SimpleNamespace

import pytest

from rocisa.code import Label, Module
from rocisa.container import MUBUFModifiers, VOP3PModifiers, sgpr, vgpr
from rocisa.enum import InstType
from rocisa.instruction import (
    BufferLoadB128, BufferStoreB128, MXMFMAInstruction, SCBranchSCC1, SWaitCnt, VMovB32,
)

from test_subtile_unschedulable_kernel import _codegenResult, restoreGlobals  # noqa: F401
from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter, SWaitCntEx
from tensilelite.Components.Subtile.LogicalScheduler import (
    DTV_MIN_MFMA_GAP, LogicalScheduler, WaitGRCounts,
)
from tensilelite.Components.Subtile.ScheduleChecks import (
    checkDirectToVgprLoadsRetireBeforeUse, checkDirectToVgprReuseGap,
)
from tensilelite.Components.Subtile.SubtileVmcntWait import (
    MAX_VMCNT, assignExactDtvWaits, bodyPredecessors, flattenBody, preloopTailSegment, truncateAfterBranch,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _gfx950(gfx950_rocisa):
    """Instruction spelling follows the active ISA."""


# ---------------------------------------------------------------------------
# Synthetic bodies.  A tile is eight VGPRs filled by two dwordx4 loads; set s window w
# lives at v[16 + 16 s + 8 w].
# ---------------------------------------------------------------------------
A_REGISTERS = frozenset(range(16, 48))


def tile(s, w):
    return 16 + 16 * s + 8 * w


def aLoad(first):
    return BufferLoadB128(dst=vgpr(first, 4), vaddr=vgpr(1), saddr=sgpr("SrdA", 4), soffset=0,
                          mubuf=MUBUFModifiers(offen=True), comment="A load")


def tileLoads(first):
    return [aLoad(first), aLoad(first + 4)]


def ldsLoad():
    return BufferLoadB128(dst=None, vaddr=vgpr(3), saddr=sgpr("SrdB", 4), soffset=0,
                          mubuf=MUBUFModifiers(offen=True, lds=True), comment="B load")


def mfma(first, acc=60):
    return MXMFMAInstruction(
        instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
        acc=vgpr(acc, 8), a=vgpr(first, 8), b=vgpr(80, 8), acc2=vgpr(acc, 8), mxsa=vgpr(3), mxsb=vgpr(7),
        vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment="MFMA")


def dtvWait(count=0):
    return SWaitCntEx(vlcnt=count, vscnt=-1, adjustVmcnt=False, dtvA=True, comment="A wait")


def plainWait(count):
    return SWaitCnt(vlcnt=count, vscnt=-1, dscnt=-1, comment="plain wait")


def loopBody(read, load, bLoads=3):
    """One main-loop copy: two slots of four MFMAs, each waiting for and reading one window of set read.

    Like the scheduler, a slot issues its next-DepthU loads (and, in the first, the B loads) behind its
    first MFMA.
    """
    return [dtvWait(), mfma(tile(read, 0)), *tileLoads(tile(load, 0)), *[ldsLoad() for _ in range(bLoads)],
            *[mfma(tile(read, 0), acc=68 + 8 * i) for i in range(3)],
            dtvWait(), mfma(tile(read, 1)), *tileLoads(tile(load, 1)),
            *[mfma(tile(read, 1), acc=92 + 8 * i) for i in range(3)]]


def preloop(bLoads=3):
    """A loads of set 0 behind B loads, so the preloop alone would give a different count."""
    return [*[ldsLoad() for _ in range(bLoads)], *tileLoads(tile(0, 0)), *tileLoads(tile(0, 1))]


def toModule(name, items):
    module = Module(name)
    for item in items:
        module.add(item)
    return module


def loopBodies():
    return {"PRELOOP": preloop(), "MAINLOOP_C0": loopBody(0, 1), "MAINLOOP_C1": loopBody(1, 0)}


def counts(assigned):
    return {(name, index): count for name, index, count in assigned}


# ---------------------------------------------------------------------------
# The counter model: the largest vmcnt that retires the producers of a register set.
# ---------------------------------------------------------------------------
def loadRegisters(inst):
    if not isinstance(inst, BufferLoadB128):
        return None
    dst = inst.getParams()[0]
    if getattr(dst, "regType", None) != "v":
        return frozenset()
    return frozenset(range(dst.regIdx, dst.regIdx + dst.regNum))


def largestRetiringCount(sequence, waitAt, registers):
    """sequence[waitAt] is a wait.  Loads retire in order, so vmcnt(c) leaves the last c in flight.

    The largest c that leaves none of the loads writing registers in flight, capped at the counter's 63.
    """
    inFlight = [regs for inst in sequence[:waitAt] if (regs := loadRegisters(inst)) is not None]
    for count in range(MAX_VMCNT, -1, -1):
        left = inFlight[-count:] if count else []
        if not any(regs & registers for regs in left):
            return count
    raise AssertionError("not even vmcnt(0) retires the producers")


def aSources(inst):
    reg = inst.a
    return frozenset(range(reg.regIdx, reg.regIdx + reg.regNum))


def waitedRegisters(body, position):
    regs = set()
    for inst in body[position + 1:]:
        if isinstance(inst, SWaitCntEx) and inst.isDtvA:
            break
        if isinstance(inst, MXMFMAInstruction):
            regs |= aSources(inst)
    return frozenset(regs)


def modelCounts(bodies, paths):
    """{(body, index): count} for every tagged wait, the least over the explicit run-order paths into its body.

    paths: lists of body names, the last being the body the wait is in.
    """
    expected = {}
    for path in paths:
        name = path[-1]
        prefix = [inst for earlier in path[:-1] for inst in bodies[earlier]]
        for index, inst in enumerate(bodies[name]):
            if not (isinstance(inst, SWaitCntEx) and inst.isDtvA):
                continue
            sequence = prefix + bodies[name]
            count = largestRetiringCount(sequence, len(prefix) + index, waitedRegisters(bodies[name], index))
            key = (name, index)
            expected[key] = min(count, expected.get(key, MAX_VMCNT))
    return expected


def resolve(bodies, predecessors=None, aRegisters=A_REGISTERS, resolved=None):
    predecessors = bodyPredecessors(2, 1) if predecessors is None else predecessors
    return assignExactDtvWaits(bodies, predecessors, aRegisters,
                               resolved=bodies.keys() if resolved is None else resolved)


# ---------------------------------------------------------------------------
# The predecessor graph.
# ---------------------------------------------------------------------------
def test_predecessors_of_a_two_copy_pgr1_loop():
    preds = bodyPredecessors(2, 1)
    assert preds["PRELOOP"] == []
    assert preds["MAINLOOP_C0"] == ["MAINLOOP_C1", "PRELOOP"]
    assert preds["MAINLOOP_C1"] == ["MAINLOOP_C0"]
    # An exit of copy 0 runs the NLL of the second unroll; the preloop skips to the one of copy 1.
    assert preds["NLL_C0"] == ["MAINLOOP_C0"]
    assert preds["NLL_C1"] == ["MAINLOOP_C1", "PRELOOP"]
    assert not any(name.startswith("NGLL") for name in preds)


def test_predecessors_of_a_pgr2_loop_go_through_the_ngll():
    preds = bodyPredecessors(2, 2)
    assert preds["NGLL_C0"] == ["MAINLOOP_C0"]
    # A skip enters through the part of the preloop up to its branch, not the whole preloop.
    assert preds["NGLL_C1"] == ["MAINLOOP_C1", "PRELOOP@NGLL"]
    assert preds["NLL_C0"] == ["NGLL_C0", "PRELOOP@NLL"]
    assert preds["NLL_C1"] == ["NGLL_C1"]
    assert preds["MAINLOOP_C0"] == ["MAINLOOP_C1", "PRELOOP"]
    assert preds["PRELOOP@NLL"] == preds["PRELOOP@NGLL"] == []


def test_predecessors_of_a_single_copy_loop():
    preds = bodyPredecessors(1, 1)
    assert preds["MAINLOOP_C0"] == ["MAINLOOP_C0", "PRELOOP"]
    assert preds["NLL_C0"] == ["MAINLOOP_C0", "PRELOOP"]


# ---------------------------------------------------------------------------
# The resolver at PGR 2 on synthetic bodies.
# ---------------------------------------------------------------------------
THREE_SETS = frozenset(range(16, 64))


def pgr2Bodies():
    """Three copies, copy c reads set c and loads set (c + 2) % 3: a producer is two copies back."""
    preloopLoads = [ldsLoad(), *tileLoads(tile(0, 0)), *tileLoads(tile(0, 1)),
                    *tileLoads(tile(1, 0)), *tileLoads(tile(1, 1))]
    bodies = {"PRELOOP": preloopLoads}
    for c in range(3):
        bodies[f"MAINLOOP_C{c}"] = loopBody(c, (c + 2) % 3)
    return bodies


def pgr2Paths():
    run = ["PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "MAINLOOP_C2"] + ["MAINLOOP_C0", "MAINLOOP_C1", "MAINLOOP_C2"] * 2
    return [run[:i + 1] for i in range(len(run)) if run[i] != "PRELOOP"]


def test_a_producer_two_bodies_back_is_found_by_the_walk_through_the_loop():
    bodies = pgr2Bodies()
    assigned = counts(resolve(bodies, bodyPredecessors(3, 2), THREE_SETS,
                              resolved=[f"MAINLOOP_C{c}" for c in range(3)]))
    expected = modelCounts(bodies, pgr2Paths())
    assert len(expected) == 6 and len(assigned) == 6
    for key, count in expected.items():
        assert bodies[key[0]][key[1]].vlcnt == count, key
    # Copy 0 reads set 0, which copy 1 loaded one body before the previous copy 2: the walk passes copy 2.
    wait = bodies["MAINLOOP_C0"][0]
    assert wait.vlcnt == modelCounts(bodies, pgr2Paths())[("MAINLOOP_C0", 0)] > 0


def test_a_preloop_skip_counts_only_the_loads_before_its_branch():
    main = [*tileLoads(tile(0, 0)), ldsLoad(), ldsLoad()]
    prefix = [*tileLoads(tile(0, 0)), ldsLoad()]
    bodies = {"PRELOOP": [*prefix, *tileLoads(tile(1, 0))],
              "PRELOOP@NLL": prefix,
              "PRELOOP@NGLL": [*prefix, *tileLoads(tile(1, 0))],
              "MAINLOOP_C0": main,
              "NGLL_C0": [ldsLoad()],
              "NLL_C0": [dtvWait(), mfma(tile(0, 0))]}
    preds = bodyPredecessors(1, 2)
    resolve(bodies, preds, resolved=["NLL_C0"])
    # Through the NGLL: two B loads and the NGLL's one behind the tile.  Through the skip: one B load.  The
    # tile loads behind the branch are not issued on that path and must not be counted.
    assert bodies["NLL_C0"][0].vlcnt == 1
    assert bodies["NLL_C0"][0].vlcnt == modelCounts(
        bodies, [["MAINLOOP_C0", "NGLL_C0", "NLL_C0"], ["PRELOOP@NLL", "NLL_C0"]])[("NLL_C0", 0)]


def test_an_ngll_entry_through_the_preloop_is_the_least_of_its_paths():
    bodies = {"PRELOOP": [*tileLoads(tile(0, 0)), *tileLoads(tile(1, 0)), ldsLoad(), ldsLoad(), ldsLoad()],
              "PRELOOP@NLL": tileLoads(tile(0, 0)),
              "PRELOOP@NGLL": [*tileLoads(tile(0, 0)), *tileLoads(tile(1, 0)), ldsLoad(), ldsLoad()],
              "MAINLOOP_C0": [*tileLoads(tile(1, 0)), *[ldsLoad() for _ in range(4)]],
              "NGLL_C0": [dtvWait(), mfma(tile(1, 0))],
              "NLL_C0": [ldsLoad()]}
    resolve(bodies, bodyPredecessors(1, 2), resolved=["NGLL_C0"])
    assert bodies["NGLL_C0"][0].vlcnt == 2     # the skip path; the loop path would give 4
    assert bodies["NGLL_C0"][0].vlcnt == modelCounts(
        bodies, [["MAINLOOP_C0", "NGLL_C0"], ["PRELOOP@NGLL", "NGLL_C0"]])[("NGLL_C0", 0)]


def test_a_branch_the_skip_segment_cannot_find_is_refused():
    with pytest.raises(RuntimeError, match="expected one branch"):
        truncateAfterBranch([ldsLoad(), ldsLoad()], "SkipToNLL")


# ---------------------------------------------------------------------------
# The resolver on synthetic bodies.
# ---------------------------------------------------------------------------
def test_a_producer_in_the_previous_body_is_counted_by_the_loads_behind_it():
    bodies = loopBodies()
    assigned = counts(resolve(bodies))
    waits = [i for i, inst in enumerate(bodies["MAINLOOP_C1"]) if isinstance(inst, SWaitCntEx)]
    assert len(waits) == 2
    # Window 0: its last load is followed by the three B loads and window 1's two loads.  Window 1: its last
    # load ends the previous body, behind it come the two window 0 loads and the three B loads of this one.
    assert [assigned[("MAINLOOP_C1", i)] for i in waits] == [5, 5]
    assert [bodies["MAINLOOP_C1"][i].vlcnt for i in waits] == [5, 5]


def test_the_count_is_the_least_over_the_predecessor_paths():
    bodies = loopBodies()
    # Behind window 0's last load the preloop has window 1's two loads and two B loads, the previous copy
    # has window 1's two and three B loads.
    bodies["PRELOOP"] = [*tileLoads(tile(0, 0)), *tileLoads(tile(0, 1)), ldsLoad(), ldsLoad()]
    assigned = counts(resolve(bodies))
    assert assigned[("MAINLOOP_C0", 0)] == 4      # via the preloop (the other path gives 5)
    assert assigned[("MAINLOOP_C0", 0)] == modelCounts(
        bodies, [["PRELOOP", "MAINLOOP_C0"], ["MAINLOOP_C1", "MAINLOOP_C0"]])[("MAINLOOP_C0", 0)]


LOOP_PATHS = [["PRELOOP", "MAINLOOP_C0"], ["MAINLOOP_C1", "MAINLOOP_C0"], ["MAINLOOP_C0", "MAINLOOP_C1"]]


def test_resolver_agrees_with_the_counter_model_on_every_wait():
    bodies = loopBodies()
    resolve(bodies)
    expected = modelCounts(bodies, LOOP_PATHS)
    assert len(expected) == 4
    for (name, index), count in expected.items():
        assert bodies[name][index].vlcnt == count, (name, index)


def test_the_count_is_exact_not_merely_safe():
    """On every path the count retires the producers, and on some path one more would not."""
    bodies = loopBodies()
    preloopBody = bodies["PRELOOP"] = [*tileLoads(tile(0, 0)), *tileLoads(tile(0, 1)), ldsLoad(), ldsLoad()]
    resolve(bodies)
    assert preloopBody is bodies["PRELOOP"]
    for (name, index), count in modelCounts(bodies, LOOP_PATHS).items():
        registers = waitedRegisters(bodies[name], index)
        perPath = []
        for path in LOOP_PATHS:
            if path[-1] != name:
                continue
            prefix = [inst for earlier in path[:-1] for inst in bodies[earlier]]
            perPath.append(largestRetiringCount(prefix + bodies[name], len(prefix) + index, registers))
        assert all(count <= most for most in perPath)
        assert any(count == most for most in perPath)


def test_a_producer_behind_a_body_with_no_a_loads_is_found_through_it():
    bodies = {
        "MAINLOOP_C0": [*tileLoads(tile(0, 0)), ldsLoad()],
        "NGLL_C0": [ldsLoad(), ldsLoad(), ldsLoad()],
        "NLL_C0": [dtvWait(), mfma(tile(0, 0))],
    }
    preds = {"MAINLOOP_C0": [], "NGLL_C0": ["MAINLOOP_C0"], "NLL_C0": ["NGLL_C0"]}
    assigned = counts(resolve(bodies, preds))
    # The last producer is the second load of the tile: one B load and three more behind it.
    assert assigned[("NLL_C0", 0)] == 4
    assert modelCounts(bodies, [["MAINLOOP_C0", "NGLL_C0", "NLL_C0"]])[("NLL_C0", 0)] == 4


def test_a_producer_in_the_same_body_is_counted_up_to_the_wait():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), ldsLoad(), dtvWait(), mfma(tile(0, 0)),
                              *tileLoads(tile(1, 0))]}
    assigned = counts(resolve(bodies, {"MAINLOOP_C0": []}))
    # Only what was issued before the wait counts: the loads behind the MFMA are not in flight yet.
    assert assigned[("MAINLOOP_C0", 3)] == 1


def test_the_count_is_clamped_to_the_six_bit_counter():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), *[ldsLoad() for _ in range(70)], dtvWait(),
                              mfma(tile(0, 0))]}
    assigned = counts(resolve(bodies, {"MAINLOOP_C0": []}))
    assert assigned[("MAINLOOP_C0", 72)] == MAX_VMCNT == 63
    assert modelCounts(bodies, [["MAINLOOP_C0"]])[("MAINLOOP_C0", 72)] == MAX_VMCNT


def test_the_wait_covers_the_registers_of_every_mfma_up_to_the_next_tagged_wait():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), ldsLoad(), ldsLoad(), *tileLoads(tile(0, 1)),
                              dtvWait(), mfma(tile(0, 0)), mfma(tile(0, 1))]}
    assigned = counts(resolve(bodies, {"MAINLOOP_C0": []}))
    # The window 1 load is the youngest producer of the two MFMAs' registers: nothing is behind it.
    assert assigned[("MAINLOOP_C0", 6)] == 0


def test_resolution_sets_the_count_and_keeps_the_tag():
    bodies = loopBodies()
    resolve(bodies)
    wait = bodies["MAINLOOP_C1"][0]
    assert wait.isDtvA and wait.vlcnt == 5 and "5 loads" in wait.comment


def test_a_missing_producer_is_an_error():
    bodies = {"MAINLOOP_C0": [ldsLoad(), dtvWait(), mfma(tile(0, 0))]}
    with pytest.raises(RuntimeError, match="no load writes"):
        resolve(bodies, {"MAINLOOP_C0": []})


def test_a_path_with_no_producer_is_an_error_even_when_another_has_one():
    bodies = loopBodies()
    bodies["PRELOOP"] = [ldsLoad()]
    with pytest.raises(RuntimeError, match="no load writes"):
        resolve(bodies)


def test_a_wait_with_no_a_mfma_behind_it_is_an_error():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), dtvWait()]}
    with pytest.raises(RuntimeError, match="no MFMA reads A"):
        resolve(bodies, {"MAINLOOP_C0": []})


def test_a_tagged_wait_in_an_unknown_region_is_an_error():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), dtvWait(), mfma(tile(0, 0))]}
    with pytest.raises(RuntimeError, match="no predecessor graph"):
        resolve(bodies, {})


def test_an_a_mfma_with_no_tagged_wait_ahead_of_it_is_an_error():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), mfma(tile(0, 0)), dtvWait(), mfma(tile(0, 0))]}
    with pytest.raises(RuntimeError, match="no direct-to-vgpr wait ahead"):
        resolve(bodies, {"MAINLOOP_C0": []})


def test_an_mfma_that_reads_no_a_register_needs_no_wait():
    initD = mfma(100)
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), initD, dtvWait(), mfma(tile(0, 0))]}
    resolve(bodies, {"MAINLOOP_C0": []})


def test_a_label_inside_a_region_is_an_error():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), Label("join", ""), dtvWait(), mfma(tile(0, 0))]}
    with pytest.raises(RuntimeError, match="label inside the region"):
        resolve(bodies, {"MAINLOOP_C0": []})


def test_a_named_vgpr_as_the_mfma_source_is_an_error_not_no_hazard():
    named = MXMFMAInstruction(
        instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
        acc=vgpr(60, 8), a=vgpr("ValuA", 8), b=vgpr(80, 8), acc2=vgpr(60, 8), mxsa=vgpr(3), mxsb=vgpr(7),
        vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment="MFMA")
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), dtvWait(), named]}
    with pytest.raises(RuntimeError, match="named vgpr"):
        resolve(bodies, {"MAINLOOP_C0": []})


def test_untagged_waits_are_left_alone():
    plain = plainWait(7)
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), plain, dtvWait(), mfma(tile(0, 0))]}
    resolve(bodies, {"MAINLOOP_C0": []})
    assert plain.vlcnt == 7


def test_flatten_body_walks_nested_modules_in_order():
    inner = toModule("inner", [ldsLoad(), dtvWait()])
    outer = toModule("outer", [aLoad(16), inner, mfma(16)])
    kinds = [type(inst).__name__ for inst in flattenBody(outer)]
    assert kinds == ["BufferLoadB128", "BufferLoadB128", "SWaitCntEx", "MXMFMAInstruction"]


# ---------------------------------------------------------------------------
# The region walk of the scheduler.
# ---------------------------------------------------------------------------
def fakeScheduler(unroll, pgr, labels):
    fake = SimpleNamespace(unroll_factor=unroll, config=SimpleNamespace(pgr=pgr), _regionLabels=set(labels))
    fake._dtvRegions = lambda module: LogicalScheduler._dtvRegions(fake, module)
    fake._dtvRequiredRegions = lambda: LogicalScheduler._dtvRequiredRegions(fake)
    return fake


def test_paths_of_a_two_copy_pgr1_loop():
    names = ["PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C0", "NLL_C1"]
    fake = fakeScheduler(2, 1, names)
    paths = [[name for name, _ in path] for path in
             LogicalScheduler._dtvPaths(fake, {name: object() for name in names})]
    assert ["PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "MAINLOOP_C0", "MAINLOOP_C1"] in paths
    # Exit from copy 0 and from copy 1, in steady state and from the first iteration.
    assert ["MAINLOOP_C0", "MAINLOOP_C1"] * 2 + ["MAINLOOP_C0", "NLL_C0"] in paths
    assert ["MAINLOOP_C0", "MAINLOOP_C1"] * 3 + ["NLL_C1"] in paths
    assert ["PRELOOP", "MAINLOOP_C0", "NLL_C0"] in paths
    assert ["PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C1"] in paths
    # The skip from the preloop reaches only the NLL of the last copy.
    assert ["PRELOOP", "NLL_C1"] in paths and ["PRELOOP", "NLL_C0"] not in paths


def test_paths_of_a_pgr2_loop_run_the_ngll_before_the_nll():
    names = ["PRELOOP", "PRELOOP@NLL", "PRELOOP@NGLL", "MAINLOOP_C0", "NGLL_C0", "NLL_C0"]
    fake = fakeScheduler(1, 2, names)
    paths = [[name for name, _ in path] for path in
             LogicalScheduler._dtvPaths(fake, {name: object() for name in names})]
    assert ["MAINLOOP_C0"] * 3 + ["NGLL_C0", "NLL_C0"] in paths
    assert ["PRELOOP", "MAINLOOP_C0", "NGLL_C0", "NLL_C0"] in paths
    # Each skip enters through its own part of the preloop.
    assert ["PRELOOP@NGLL", "NGLL_C0", "NLL_C0"] in paths
    assert ["PRELOOP@NLL", "NLL_C0"] in paths
    assert ["PRELOOP", "NGLL_C0", "NLL_C0"] not in paths


def test_paths_of_a_three_copy_pgr2_loop_enter_the_nll_of_copy_one_from_the_preloop():
    names = ["PRELOOP", "PRELOOP@NLL", "PRELOOP@NGLL"] + [
        f"{kind}_C{c}" for kind in ("MAINLOOP", "NGLL", "NLL") for c in range(3)]
    fake = fakeScheduler(3, 2, names)
    paths = [[name for name, _ in path] for path in
             LogicalScheduler._dtvPaths(fake, {name: object() for name in names})]
    for c in range(3):
        assert ["MAINLOOP_C0", "MAINLOOP_C1", "MAINLOOP_C2"] * 2 + [f"MAINLOOP_C{k}" for k in range(c + 1)] + [
            f"NGLL_C{c}", f"NLL_C{c}"] in paths
    # (c + pgr) % unroll == 0 only for c = 1; the NGLL entry is the last copy's.
    assert ["PRELOOP@NLL", "NLL_C1"] in paths
    assert not any(path[0] == "PRELOOP@NLL" and path[-1] != "NLL_C1" for path in paths)
    assert ["PRELOOP@NGLL", "NGLL_C2", "NLL_C2"] in paths


def test_a_tagged_wait_outside_the_resolved_regions_is_refused():
    fake = fakeScheduler(1, 1, ["TAILLOOP"])
    module = toModule("all", [toModule("TAILLOOP", [dtvWait(), mfma(tile(0, 0))])])
    with pytest.raises(RuntimeError, match="no wait resolver"):
        LogicalScheduler._dtvBodies(fake, module)


def test_a_missing_region_is_refused():
    fake = fakeScheduler(2, 1, ["PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C0"])
    module = toModule("all", [toModule(name, [mfma(tile(0, 0))])
                              for name in ("PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C0")])
    with pytest.raises(RuntimeError, match=r"expect the regions \['NLL_C1'\]"):
        LogicalScheduler._dtvBodies(fake, module)


def test_the_required_regions_follow_the_pgr():
    assert LogicalScheduler._dtvRequiredRegions(fakeScheduler(2, 1, [])) == [
        "PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C0", "NLL_C1"]
    assert "NGLL_C0" in LogicalScheduler._dtvRequiredRegions(fakeScheduler(1, 2, []))


def test_a_region_emitted_twice_is_refused():
    fake = fakeScheduler(1, 1, ["NLL_C0"])
    module = toModule("all", [toModule("NLL_C0", [mfma(tile(0, 0))]), toModule("NLL_C0", [mfma(tile(0, 0))])])
    with pytest.raises(RuntimeError, match="emitted 2 times"):
        LogicalScheduler._dtvBodies(fake, module)


# ---------------------------------------------------------------------------
# The checks, on correct and on hand-broken schedules.
# ---------------------------------------------------------------------------
def runOrder(*bodies):
    return [(f"body{i}", toModule(f"body{i}", body)) for i, body in enumerate(bodies)]


def test_a_correct_schedule_passes_both_checks():
    bodies = loopBodies()
    resolve(bodies)
    path = [(name, toModule(name, bodies[name]))
            for name in ("MAINLOOP_C0", "MAINLOOP_C1", "MAINLOOP_C0", "MAINLOOP_C1")]
    assert checkDirectToVgprLoadsRetireBeforeUse(path, A_REGISTERS) == 32
    # A slot's loads follow its first MFMA, so a register is reused five MFMAs after its last read.
    assert checkDirectToVgprReuseGap(path, A_REGISTERS, DTV_MIN_MFMA_GAP) == 16


def test_retire_check_fires_when_an_mfma_runs_before_the_retiring_wait():
    broken = [*tileLoads(tile(0, 0)), dtvWait(1), mfma(tile(0, 0))]
    with pytest.raises(RuntimeError, match="has not retired"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder(broken), A_REGISTERS)
    fixed = [*tileLoads(tile(0, 0)), dtvWait(0), mfma(tile(0, 0))]
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder(fixed), A_REGISTERS) == 1


def test_retire_check_fires_when_there_is_no_wait_at_all():
    with pytest.raises(RuntimeError, match="has not retired"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder([*tileLoads(tile(0, 0)), mfma(tile(0, 0))]), A_REGISTERS)


def test_retire_check_keeps_in_flight_what_a_count_leaves_behind():
    # vmcnt(2) leaves the last two loads in flight; the first two are the tile's.
    body = [*tileLoads(tile(0, 0)), ldsLoad(), ldsLoad(), dtvWait(2), mfma(tile(0, 0))]
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS) == 1
    body = [*tileLoads(tile(0, 0)), ldsLoad(), ldsLoad(), dtvWait(3), mfma(tile(0, 0))]
    with pytest.raises(RuntimeError, match="has not retired"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS)


def test_a_wait_that_does_not_count_vmem_retires_nothing():
    body = [*tileLoads(tile(0, 0)), SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment="lgkm"), mfma(tile(0, 0))]
    with pytest.raises(RuntimeError, match="has not retired"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS)


def test_loads_in_flight_cross_the_body_boundary():
    first, second = [*tileLoads(tile(0, 0))], [dtvWait(1), mfma(tile(0, 0))]
    with pytest.raises(RuntimeError, match="has not retired"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder(first, second), A_REGISTERS)


def test_retire_check_fires_on_a_valu_that_writes_an_in_flight_a_register():
    broken = [*tileLoads(tile(0, 0)), VMovB32(dst=vgpr(17), src=0, comment="clobber")]
    with pytest.raises(RuntimeError, match="v17 is used"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder(broken), A_REGISTERS)
    fixed = [*tileLoads(tile(0, 0)), dtvWait(0), VMovB32(dst=vgpr(17), src=0, comment="clobber")]
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder(fixed), A_REGISTERS) == 0


def test_retire_check_fires_on_a_store_that_reads_an_in_flight_a_register():
    store = BufferStoreB128(src=vgpr(16, 4), vaddr=vgpr(1), saddr=sgpr("SrdD", 4), soffset=0,
                            mubuf=MUBUFModifiers(offen=True), comment="store")
    with pytest.raises(RuntimeError, match="v16 is used"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder([aLoad(16), store]), A_REGISTERS)


def test_retire_check_fires_on_a_second_load_into_registers_still_being_filled():
    with pytest.raises(RuntimeError, match="v16 is used"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder([aLoad(16), aLoad(16)]), A_REGISTERS)
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder([aLoad(16), dtvWait(0), aLoad(16)]), A_REGISTERS) == 0


def test_retire_check_ignores_loads_outside_the_a_registers():
    body = [aLoad(100), VMovB32(dst=vgpr(100), src=0, comment="not A"), mfma(tile(0, 0))]
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS) == 1


def mfmasBetween(count):
    return [mfma(tile(1, 0), acc=60 + 8 * i) for i in range(count)]


def test_reuse_gap_check_fires_when_a_load_follows_the_last_reader_too_closely():
    broken = [mfma(tile(0, 0)), *mfmasBetween(1), aLoad(tile(0, 0))]
    with pytest.raises(RuntimeError, match="1 MFMAs after"):
        checkDirectToVgprReuseGap(runOrder(broken), A_REGISTERS, 4)
    # Only the MFMAs behind the last reader of the register count, whatever came before it.
    broken = [mfma(tile(0, 0)), mfma(tile(0, 0)), *mfmasBetween(2), aLoad(tile(0, 0))]
    with pytest.raises(RuntimeError, match="2 MFMAs after"):
        checkDirectToVgprReuseGap(runOrder(broken), A_REGISTERS, 4)


def test_reuse_gap_check_passes_at_the_minimum_gap():
    body = [mfma(tile(0, 0)), *mfmasBetween(4), aLoad(tile(0, 0))]
    assert checkDirectToVgprReuseGap(runOrder(body), A_REGISTERS, 4) == 1
    with pytest.raises(RuntimeError, match="3 MFMAs after"):
        checkDirectToVgprReuseGap(runOrder([mfma(tile(0, 0)), *mfmasBetween(3), aLoad(tile(0, 0))]),
                                  A_REGISTERS, 4)


def test_reuse_gap_check_does_not_hold_a_load_with_no_earlier_reader():
    assert checkDirectToVgprReuseGap(runOrder([aLoad(tile(0, 0))]), A_REGISTERS, 4) == 1


def test_reuse_gap_check_counts_a_partial_overlap():
    # The load fills v20..v23, read by the MFMA of v16..v23.
    broken = [mfma(tile(0, 0)), aLoad(20)]
    with pytest.raises(RuntimeError, match="v20"):
        checkDirectToVgprReuseGap(runOrder(broken), A_REGISTERS, 4)


def test_reuse_gap_check_walks_across_bodies():
    first = [mfma(tile(0, 0))]
    second = [*mfmasBetween(2), aLoad(tile(0, 0))]
    with pytest.raises(RuntimeError, match="2 MFMAs after"):
        checkDirectToVgprReuseGap(runOrder(first, second), A_REGISTERS, 4)


def test_checks_find_nothing_in_a_sequence_with_no_a():
    body = [ldsLoad(), plainWait(0)]
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS) == 0
    assert checkDirectToVgprReuseGap(runOrder(body), A_REGISTERS, 4) == 0


# ---------------------------------------------------------------------------
# The tail loop.  Its A tiles share no register with the main loop's: the main set
# of window w is v[tile(0, w)], the tail's is v[TAIL_BASE + 8 w], clear of the accumulators and B.
# ---------------------------------------------------------------------------
TAIL_BASE = 128


def tailLoads(window):
    return tileLoads(TAIL_BASE + 8 * window)


def tailBody(*, wait=None, reads=(0, 1)):
    """The tail: the B load, every window's A tile, one drain, then one MFMA per window read."""
    body = [ldsLoad(), *tailLoads(0), *tailLoads(1), plainWait(0) if wait is None else wait]
    return body + [mfma(TAIL_BASE + 8 * window) for window in reads]


def nllBody():
    return [dtvWait(0), mfma(tile(0, 0)), mfma(tile(0, 1))]


def tailChecker(*entries):
    """A stand-in for the scheduler holding what emitMainAndExitLoops keeps for the tail."""
    tiles = [SimpleNamespace(regList=SimpleNamespace(indices=list(range(TAIL_BASE + 8 * w, TAIL_BASE + 8 * w + 8))))
             for w in range(2)]
    return SimpleNamespace(
        _dtvMainARegisters=A_REGISTERS, vgprTilesA=tiles,
        _dtvTailEntryPaths=[[(f"entry{i}", toModule(f"entry{i}", entry))] for i, entry in enumerate(entries)])


def checkTail(body, *entries):
    LogicalScheduler._checkDtvTail(tailChecker(*(entries or (nllBody(),))), toModule("TAILLOOP", body))


def test_a_tail_that_drains_before_its_mfmas_passes_after_the_nll():
    checkTail(tailBody())


def test_the_tail_path_check_holds_for_every_entry():
    checkTail(tailBody(), nllBody(), [mfma(tile(0, 0))], [])


def test_the_tail_check_fires_on_an_a_mfma_with_a_load_in_flight():
    with pytest.raises(RuntimeError, match="has not retired"):
        checkTail(tailBody(wait=plainWait(1)))
    with pytest.raises(RuntimeError, match="has not retired"):
        checkTail(tailBody(wait=SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment="lgkm")))


def test_the_tail_check_fires_on_a_tail_load_into_a_register_the_nll_still_reads():
    # The main-loop set is read by the NLL's last MFMAs, so a tail load there must wait the gap out.
    aliased = [ldsLoad(), *tileLoads(tile(0, 1)), plainWait(0), mfma(tile(0, 1))]
    with pytest.raises(RuntimeError, match="below"):
        checkTail(aliased)


def test_the_tail_check_fires_on_a_tail_load_too_close_to_an_earlier_tail_mfma():
    body = [ldsLoad(), *tailLoads(0), plainWait(0), mfma(TAIL_BASE), *tailLoads(0), plainWait(0), mfma(TAIL_BASE)]
    with pytest.raises(RuntimeError, match="below"):
        checkTail(body)


def test_the_tail_check_needs_an_a_mfma_and_an_a_load_in_the_tail():
    with pytest.raises(RuntimeError, match="found no A MFMA"):
        checkTail([ldsLoad(), *tailLoads(0), plainWait(0)])
    with pytest.raises(RuntimeError, match="found no A load"):
        checkTail([ldsLoad(), plainWait(0), mfma(tile(0, 0))])


def test_a_tagged_wait_in_the_tail_is_refused_not_left_uncounted():
    with pytest.raises(RuntimeError, match="no wait resolver"):
        checkTail(tailBody(wait=dtvWait(0)))


def test_the_resolver_does_not_need_the_tail():
    bodies = loopBodies()
    # The tail is neither a region nor a predecessor: nothing about it is resolved or required.
    assigned = resolve(bodies)
    assert {name for name, _index, _count in assigned} == bodies.keys() - {"PRELOOP"}
    assert not any("TAIL" in name for name in bodyPredecessors(2, 1))


def skipGrPreloop(jump=True):
    body = [*preloop(), Label("SkipPreloopGR", ""), mfma(100)]
    return body + ([SCBranchSCC1(labelName=Label("SkipToEnd", "").getLabelName(), comment="tail only")]
                   if jump else []) + [dtvWait(), mfma(tile(0, 0))]


def test_the_skip_gr_label_is_a_join_only_the_tail_branch_leaves():
    # The tail-only entry skips the prefetch, so the label cannot reach the main loop when the branch follows it.
    bodies = {"PRELOOP": skipGrPreloop()}
    resolve(bodies, {"PRELOOP": []})
    # The two loads of the second tile follow the producer of the first.
    assert bodies["PRELOOP"][-2].vlcnt == 2


def test_the_skip_gr_label_without_the_tail_branch_is_still_a_join():
    with pytest.raises(RuntimeError, match="label inside the region"):
        resolve({"PRELOOP": skipGrPreloop(jump=False)}, {"PRELOOP": []})


def test_the_tail_entry_segment_of_the_preloop_runs_from_the_skip_label_to_the_branch():
    body = skipGrPreloop()
    segment = preloopTailSegment(body)
    assert segment[0] is body[len(preloop())]
    assert isinstance(segment[-1], SCBranchSCC1)
    assert not [inst for inst in segment if isinstance(inst, BufferLoadB128)]
    with pytest.raises(RuntimeError, match="expected one label_SkipPreloopGR"):
        preloopTailSegment(preloop())


# ---------------------------------------------------------------------------
# Waits of the other tensors count the A loads.
# ---------------------------------------------------------------------------
def emitterFor(dtv):
    tileInfoA = SimpleNamespace(mmaTileShape=[16, 128], bpe=1, loadRatioGR=0.5, numGRTotal=3,
                                localMMATileGrid=[2, 2])
    tileInfoB = SimpleNamespace(loadRatioGR=1.0, numGRTotal=4)
    return SimpleNamespace(
        kernel={"WavefrontSize": 64, "enableTDMA": False, "enableTDMB": False},
        config=SimpleNamespace(dtvTensors=("A",) if dtv else (), numSubIterK=2),
        tileInfoA=tileInfoA, tileInfoB=tileInfoB, tileInfoMap={})


def emitCount(emitter, **counts):
    source = SimpleNamespace(wait_gr_counts=WaitGRCounts(**counts), force_drain=False, adjustVmcnt=True,
                             dtvA=False, progressive=False)
    (wait,) = InstructionEmitter.emit_wait_gr(emitter, source)
    return wait.vlcnt


def test_placement_counts_convert_a_direct_to_vgpr_atom_to_its_load_count():
    # Three A atoms of two loads each, two B subtiles of one.
    assert emitCount(emitterFor(True), A=3, B=2, use_gr_placement_counts=True) == 3 * 2 + 2
    # Without the operand the ceil of the LDS-path ratio stands.
    assert emitCount(emitterFor(False), A=3, B=2, use_gr_placement_counts=True) == 3 * 2 + 2


def test_placement_counts_of_the_lds_path_still_use_the_load_ratio():
    emitter = emitterFor(False)
    emitter.tileInfoA.loadRatioGR = 2.0
    assert emitCount(emitter, A=3, B=2, use_gr_placement_counts=True) == 2 + 2


def test_num_gr_total_counts_every_a_load_of_one_depthu():
    # Two wave-local tiles, two K windows, two loads each; B's numGRTotal.
    assert emitCount(emitterFor(True), use_num_gr_total=True) == 2 * 2 * 2 + 4
    assert emitCount(emitterFor(False), use_num_gr_total=True) == 3 + 4


# ---------------------------------------------------------------------------
# The real kernels.
# ---------------------------------------------------------------------------
_MI = [16, 16, 128, 1, 1, 2, 2, 2, 1]
_PARAMS = {"DirectToLds": 1, "DirectToVgprA": True, "AssertSummationElementMultiple": 256,
           "AssertFree0ElementMultiple": 16}
_A_LOAD = re.compile(r"^buffer_load_dwordx4 v\[(\d+):(\d+)\],")
_A_MFMA = re.compile(r"^v_mfma\S+ acc\[\d+:\d+\], v\[(\d+):(\d+)\],")
_WAIT = re.compile(r"^s_waitcnt vmcnt\((\d+)\)")


def parseEvents(lines):
    """('load', regs), ('wait', count, isA) and ('mfma', regs) of asm lines, in order."""
    events = []
    for line in lines:
        code, _, comment = line.partition("//")
        code = code.strip()
        if match := _A_LOAD.match(code):
            events.append(("load", frozenset(range(int(match[1]), int(match[2]) + 1))))
        elif code.startswith("buffer_load"):
            events.append(("load", frozenset()))
        elif match := _WAIT.match(code):
            events.append(("wait", int(match[1]), "direct-to-vgpr A" in comment))
        elif match := _A_MFMA.match(code):
            events.append(("mfma", frozenset(range(int(match[1]), int(match[2]) + 1))))
    return events


def loopCopies(src):
    """The events of each unrolled main-loop copy, from LoopBeginL to the back edge."""
    lines = src.splitlines()
    begin = lines.index("label_LoopBeginL:")
    end = next(i for i in range(begin, len(lines)) if lines[i].startswith("s_cbranch_scc0 label_LoopBeginL"))
    copies, current = [], []
    for line in lines[begin + 1:end + 1]:
        current.append(line)
        if line.startswith(("s_cbranch_scc1 label_ExitC", "s_cbranch_scc0 label_LoopBeginL")):
            copies.append(parseEvents(current))
            current = []
    return copies


def modelWaitCount(events, at):
    """Largest vmcnt at events[at] that retires the loads of the registers of the MFMAs behind it."""
    registers = set()
    for kind, *rest in events[at + 1:]:
        if kind == "wait" and rest[1]:
            break
        if kind == "mfma":
            registers |= rest[0]
    inFlight = [rest[0] for kind, *rest in events[:at] if kind == "load"]
    for count in range(MAX_VMCNT, -1, -1):
        left = inFlight[-count:] if count else []
        if not any(regs & registers for regs in left):
            return count
    raise AssertionError("no count retires the producers")


@pytest.mark.parametrize("algorithm", ["MultipleBuffer", "SingleBuffer"])
@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("scaleFree", [None, 32], ids=["scale-1001", "scale-1020"])
def test_generated_kernel_counts_its_a_waits_and_never_drains_in_the_loop(restoreGlobals, scaleFree, pgr, algorithm):
    problemType = {"SwizzleTensorA": True}
    if scaleFree:
        problemType["MXBlockFreeA"] = scaleFree
    params = dict(_PARAMS, PrefetchGlobalRead=pgr, GlobalSplitUAlgorithm=algorithm)
    result = _codegenResult(_MI, [32, 4, 1], problemType, params)
    assert result.err == 0
    # The fused store arms are not modelled, so the kernel keeps its plain epilogue under every algorithm.
    assert "FUSED" not in result.src and "_INIT start" not in result.src
    copies = loopCopies(result.src)
    # The PGR 2 loop unrolls to six copies.
    assert len(copies) == {1: 2, 2: 6}[pgr]

    # The loop never drains: every wait in it leaves loads in flight, A's or not.
    assert all(event[1] > 0 for copy in copies for event in copy if event[0] == "wait" and event[2])

    # One tagged wait per K window ahead of each pair of MFMAs, counted by the model on the steady state.
    steady = copies * 2
    checked = 0
    events = [event for copy in steady for event in copy]
    for at, event in enumerate(events):
        if event[0] != "wait" or not event[2] or at < len(events) // 2:
            continue
        assert event[1] == modelWaitCount(events, at)
        checked += 1
    assert checked == 2 * len(copies)
    for copy in copies:
        assert sum(1 for event in copy if event[0] == "wait" and event[2]) == 2
        assert sum(1 for event in copy if event[0] == "mfma") == 8
