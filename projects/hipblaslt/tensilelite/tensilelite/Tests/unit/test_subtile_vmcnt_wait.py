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
from rocisa.container import ContinuousRegister, MUBUFModifiers, VOP3PModifiers, sgpr, vgpr
from rocisa.enum import InstType
from rocisa.instruction import (
    BufferLoadB128, BufferStoreB128, MXMFMAInstruction, SBranch, SCBranchSCC1, SCLongBranchScc1, SLoadB32, SWaitCnt,
    VMovB32,
)

from test_subtile_unschedulable_kernel import _codegenResult, restoreGlobals  # noqa: F401
from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter, SWaitCntEx
from tensilelite.Components.Subtile.LogicalScheduler import (
    DTV_MIN_MFMA_GAP, LogicalScheduler, UnschedulableKernelError, WaitGRCounts,
)
from tensilelite.Components.Subtile.ScheduleChecks import (
    _BodySequence, checkDirectToVgprKeepsLiveA, checkDirectToVgprLoadsRetireBeforeUse, checkDirectToVgprReuseGap,
)
from tensilelite.Components.Subtile.SubtileVmcntWait import (
    MAX_VMCNT, assignExactDtvWaits, bodyPredecessors, flattenBody, fusedArmName, isRegionBody, loadFreeStages,
    loadSkippingRuns, preloopSkipSegments, preloopTailSegment, preloopWaitRuns, truncateAfterBranch,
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


def test_the_load_free_stages_end_in_the_nll_and_number_the_prefetch_depth():
    assert [loadFreeStages(pgr) for pgr in (1, 2, 3)] == [
        ("NLL",), ("NGLL", "NLL"), ("NGLLFirst", "NGLL", "NLL")]


def test_pgr3_preloop_skips_end_at_their_own_branch():
    assert preloopSkipSegments(3) == {
        "PRELOOP@NLL": "SkipToNLL", "PRELOOP@NGLL": "SkipToNGLL", "PRELOOP@NGLLFirst": "SkipToNGLLFirst"}
    assert preloopSkipSegments(2) == {"PRELOOP@NLL": "SkipToNLL", "PRELOOP@NGLL": "SkipToNGLL"}
    assert preloopSkipSegments(1) == {}


@pytest.mark.parametrize("name, accepted", [
    ("PRELOOP", True), ("MAINLOOP_C0", True), ("NGLLFirst_C3", True), ("NGLL_C12", True), ("NLL_C0", True),
    ("NGLL_C0_INIT", True), ("NLL_C12_FUSED", True),
    ("PRELOOP@NGLLFirst", False), ("NGLLFirst_C", False), ("NGLLFirst", False), ("NGLLFirst_C0_INIT", False),
    ("NLL_C0_INIT", False), ("NGLL_C0_FUSED", False), ("NLL_C_FUSED", False), ("TAILLOOP", False)])
def test_region_names_include_the_first_ngll_body_and_the_fused_arms(name, accepted):
    assert isRegionBody(name) is accepted


def withPrefixes(sequences):
    """Every sequence cut after each of its regions, so each region is the last of a run."""
    return [sequence[:i + 1] for sequence in sequences for i in range(len(sequence))]


def runtimeSequences(unrollFactor, pgr, maxTiles):
    """The regions each run executes in order, from the control flow of emitMainAndExitLoops.

    A run over n macro tiles: with n <= pgr the preloop skips (LE n) to the stage with n tiles left, entered at
    the copy whose unroll index for that stage is 0; otherwise the loop runs n - pgr bodies, exits from the copy
    that ran last and every load-free stage follows.
    """
    stages = loadFreeStages(pgr)
    sequences = []
    for n in range(1, maxTiles + 1):
        if n <= pgr:
            j = pgr - n + 1
            copy = (-j) % unrollFactor
            entry = f"PRELOOP@{stages[j - 1]}" if pgr >= 2 else "PRELOOP"
            sequences.append([entry] + [f"{stage}_C{copy}" for stage in stages[j - 1:]])
            continue
        bodies = n - pgr
        loop = [f"MAINLOOP_C{i % unrollFactor}" for i in range(bodies)]
        copy = (bodies - 1) % unrollFactor
        sequences.append(["PRELOOP"] + loop + [f"{stage}_C{copy}" for stage in stages])
    return sequences


@pytest.mark.parametrize("pgr", [1, 2, 3])
@pytest.mark.parametrize("unrollFactor", [1, 3, 4, 6])
def test_the_predecessor_graph_is_exactly_the_runtime_control_flow(unrollFactor, pgr):
    preds = bodyPredecessors(unrollFactor, pgr)
    edges = {(before, name) for name, befores in preds.items() for before in befores}
    seen = set()
    for sequence in runtimeSequences(unrollFactor, pgr, 3 * unrollFactor + pgr + 2):
        for before, after in zip(sequence, sequence[1:]):
            seen.add((before, after))
            assert before in preds[after], (before, after)
    assert seen == edges


def test_the_prefetch_depth_must_be_modelled():
    with pytest.raises(AssertionError, match="PGR 1 to 3"):
        bodyPredecessors(4, 4)


def test_predecessors_of_a_fused_pgr2_loop_give_both_arms_the_predecessors_of_the_plain_one():
    preds = bodyPredecessors(2, 2, fused=True)
    assert preds["NGLL_C0_INIT"] == preds["NGLL_C0"] == ["MAINLOOP_C0"]
    assert preds["NGLL_C1_INIT"] == preds["NGLL_C1"] == ["MAINLOOP_C1", "PRELOOP@NGLL"]
    # What follows an NGLL can follow either of its arms, and the preloop skip feeds both NLL arms.
    assert preds["NLL_C0"] == preds["NLL_C0_FUSED"] == ["NGLL_C0", "NGLL_C0_INIT", "PRELOOP@NLL"]
    assert preds["NLL_C1"] == preds["NLL_C1_FUSED"] == ["NGLL_C1", "NGLL_C1_INIT"]
    assert preds["MAINLOOP_C0"] == ["MAINLOOP_C1", "PRELOOP"]


@pytest.mark.parametrize("pgr", [1, 2, 3])
@pytest.mark.parametrize("unrollFactor", [1, 3])
def test_a_plain_loop_has_no_fused_arm_and_a_fused_one_only_adds_them(unrollFactor, pgr):
    plain = bodyPredecessors(unrollFactor, pgr)
    assert bodyPredecessors(unrollFactor, pgr, fused=False) == plain
    assert not any(name.endswith(("_INIT", "_FUSED")) for name in plain)
    fused = bodyPredecessors(unrollFactor, pgr, fused=True)
    assert all(name in plain or name.endswith(("_INIT", "_FUSED")) for name in fused)
    for name, befores in plain.items():
        assert [before for before in fused[name] if not before.endswith("_INIT")] == befores


@pytest.mark.parametrize("unrollFactor", [1, 3])
def test_the_fused_graph_allows_every_run_of_the_runtime_control_flow(unrollFactor):
    """A wave takes both fused arms or both plain ones; the graph also lets the arms mix, and nothing else."""
    preds = bodyPredecessors(unrollFactor, 2, fused=True)
    armed = {"NGLL": "_INIT", "NLL": "_FUSED"}
    seen = set()
    for sequence in runtimeSequences(unrollFactor, 2, 3 * unrollFactor + 4):
        for chain in (sequence, [name + armed[name.split("_")[0]] if name.split("_")[0] in armed else name
                                 for name in sequence]):
            for before, after in zip(chain, chain[1:]):
                seen.add((before, after))
                assert before in preds[after], (before, after)
    edges = {(before, name) for name, befores in preds.items() for before in befores}
    mixed = {(before, after) for before, after in edges - seen
             if before.startswith("NGLL_C") and after.startswith("NLL_C")}
    assert edges - seen == mixed


def test_the_fused_arm_names():
    assert fusedArmName("NGLL", 3) == "NGLL_C3_INIT" and fusedArmName("NLL", 0) == "NLL_C0_FUSED"
    assert isRegionBody(fusedArmName("NGLL", 3)) and isRegionBody(fusedArmName("NLL", 0))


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
# The fused arms (PostLoopStoreInNll) on synthetic bodies: one copy, PGR 2.
# ---------------------------------------------------------------------------
def biasLoad():
    return BufferLoadB128(dst=vgpr(100, 4), vaddr=vgpr(2), saddr=sgpr("SrdBias", 4), soffset=0,
                          mubuf=MUBUFModifiers(offen=True), comment="bias load")


def fusedBodies(loopLoads=()):
    """Plain arms and fused arms of one PGR 2 copy.

    The fused NLL arm is its loop part and a store part, in run order: the store holds a bias load and the
    MFMA of the second window that the weave moved out of the loop part, behind the last tagged wait.
    loopLoads are issued in the loop part between the first MFMA and the second wait.
    """
    window = [*tileLoads(tile(0, 0)), *tileLoads(tile(0, 1))]
    nll = [dtvWait(), mfma(tile(0, 0)), *loopLoads, dtvWait(), mfma(tile(0, 1))]
    loop = Module("NLL_C0_FUSED")
    for inst in nll[:-1]:
        loop.add(inst)
    store = toModule("store", [biasLoad(), mfma(tile(0, 1), acc=76)])
    fused = flattenBody(_BodySequence("NLL_C0_FUSED", [loop, store]))
    plain = [dtvWait(), mfma(tile(0, 0)), *loopLoads, dtvWait(), mfma(tile(0, 1))]
    bodies = {"PRELOOP": [ldsLoad(), *window, *tileLoads(tile(1, 0)), ldsLoad()],
              "PRELOOP@NLL": [*window, ldsLoad(), ldsLoad(), ldsLoad()],
              "PRELOOP@NGLL": [ldsLoad(), *window, *tileLoads(tile(1, 0))],
              "MAINLOOP_C0": [*window, ldsLoad(), ldsLoad()],
              "NGLL_C0": [ldsLoad()],
              "NGLL_C0_INIT": [ldsLoad(), VMovB32(dst=vgpr(120), src=0, comment="coord")],
              "NLL_C0": plain,
              "NLL_C0_FUSED": fused}
    return bodies


FUSED_PATHS = [["MAINLOOP_C0", "NGLL_C0", "NLL_C0"], ["MAINLOOP_C0", "NGLL_C0_INIT", "NLL_C0_FUSED"],
               ["PRELOOP@NLL", "NLL_C0"], ["PRELOOP@NLL", "NLL_C0_FUSED"],
               ["PRELOOP@NGLL", "NGLL_C0", "NLL_C0"], ["PRELOOP@NGLL", "NGLL_C0_INIT", "NLL_C0_FUSED"]]


def test_the_waits_of_both_fused_arms_agree_with_the_counter_model_on_every_run():
    bodies = fusedBodies()
    resolve(bodies, bodyPredecessors(1, 2, fused=True), THREE_SETS, resolved=["NLL_C0", "NLL_C0_FUSED"])
    expected = modelCounts(bodies, FUSED_PATHS)
    assert len(expected) == 4
    for (name, index), count in expected.items():
        assert bodies[name][index].vlcnt == count, (name, index)
    # Both arms issue the same loads, so they wait alike; the second wait is the nonzero one.
    plain = [inst.vlcnt for inst in bodies["NLL_C0"] if isinstance(inst, SWaitCntEx)]
    fused = [inst.vlcnt for inst in bodies["NLL_C0_FUSED"] if isinstance(inst, SWaitCntEx)]
    assert plain == fused and plain[1] > 0


def test_a_load_of_the_fused_arm_between_the_producer_and_the_wait_is_counted_and_one_after_the_wait_is_not():
    without, withLoad = fusedBodies(), fusedBodies(loopLoads=[biasLoad()])
    for bodies in (without, withLoad):
        resolve(bodies, bodyPredecessors(1, 2, fused=True), THREE_SETS, resolved=["NLL_C0_FUSED"])
    waits = lambda bodies: [inst.vlcnt for inst in bodies["NLL_C0_FUSED"] if isinstance(inst, SWaitCntEx)]
    # The bias load of the store part runs behind the last wait in both bodies; the one in the loop part is behind
    # the first wait and ahead of the second.
    assert waits(withLoad)[0] == waits(without)[0]
    assert waits(withLoad)[1] == waits(without)[1] + 1


def test_the_weave_moved_mfma_in_the_store_part_is_covered_by_the_last_wait_of_the_loop_part():
    bodies = fusedBodies()
    resolve(bodies, bodyPredecessors(1, 2, fused=True), THREE_SETS, resolved=["NLL_C0_FUSED"])
    body = bodies["NLL_C0_FUSED"]
    last = max(i for i, inst in enumerate(body) if isinstance(inst, SWaitCntEx))
    assert [type(inst).__name__ for inst in body[last + 1:]] == ["BufferLoadB128", "MXMFMAInstruction"]
    # The check of the fused run sees the retiring wait ahead of the moved MFMA, and the bias load is no A load.
    run = [(name, toModule(name, bodies[name])) for name in ("MAINLOOP_C0", "NGLL_C0_INIT", "NLL_C0_FUSED")]
    assert checkDirectToVgprLoadsRetireBeforeUse(run, THREE_SETS) == 2


def test_a_fused_arm_with_a_moved_mfma_and_no_wait_ahead_of_it_is_an_error():
    body = flattenBody(_BodySequence("NLL_C0_FUSED", [toModule("store", [mfma(tile(0, 1))])]))
    with pytest.raises(RuntimeError, match="no direct-to-vgpr wait ahead"):
        assignExactDtvWaits({"NLL_C0_FUSED": body}, bodyPredecessors(1, 1, fused=True), THREE_SETS,
                            resolved=["NLL_C0_FUSED"])


# ---------------------------------------------------------------------------
# A store that takes registers from the A sets it believes dead.
# ---------------------------------------------------------------------------
def storeTemp(first, comment="store temp"):
    return VMovB32(dst=vgpr(first), src=0, comment=comment)


def test_a_store_temp_in_an_a_set_a_later_mfma_reads_is_refused():
    broken = [aLoad(tile(0, 1)), aLoad(tile(0, 1) + 4), dtvWait(0), storeTemp(tile(0, 1) + 2), mfma(tile(0, 1))]
    with pytest.raises(RuntimeError, match=f"overwrites v{tile(0, 1) + 2}, an A register a later MFMA reads"):
        checkDirectToVgprKeepsLiveA(runOrder(broken), A_REGISTERS)


def test_a_store_temp_in_a_dead_set_is_allowed_and_so_is_one_after_the_last_read():
    lent = [mfma(tile(0, 0)), storeTemp(tile(1, 0)), storeTemp(tile(0, 0)), mfma(tile(0, 1))]
    assert checkDirectToVgprKeepsLiveA(runOrder(lent), A_REGISTERS) == 2


def test_a_store_temp_that_the_next_a_load_refills_before_the_read_is_allowed():
    body = [storeTemp(tile(0, 0)), aLoad(tile(0, 0)), aLoad(tile(0, 0) + 4), dtvWait(0), mfma(tile(0, 0))]
    assert checkDirectToVgprKeepsLiveA(runOrder(body), A_REGISTERS) == 1


def test_an_instruction_that_updates_an_a_register_in_place_keeps_its_value():
    inPlace = VMovB32(dst=vgpr(tile(0, 0)), src=vgpr(tile(0, 0)), comment="mask")
    assert checkDirectToVgprKeepsLiveA(runOrder([aLoad(tile(0, 0)), dtvWait(0), inPlace, mfma(tile(0, 0))]),
                                       A_REGISTERS) == 1


def test_the_live_check_walks_across_bodies_and_counts_only_the_mfmas_that_read_a():
    loopPart, storePart = [mfma(tile(0, 0)), mfma(tile(1, 0))], [storeTemp(tile(1, 0))]
    assert checkDirectToVgprKeepsLiveA(runOrder(loopPart, storePart), A_REGISTERS) == 2
    with pytest.raises(RuntimeError, match="body0"):
        checkDirectToVgprKeepsLiveA(runOrder(storePart, loopPart), A_REGISTERS)
    assert checkDirectToVgprKeepsLiveA(runOrder([ldsLoad(), plainWait(0)]), A_REGISTERS) == 0


def test_a_store_temp_in_a_set_whose_load_is_still_in_flight_is_refused_by_the_retire_check():
    # The lent set of the negative control: a store takes a set the next tile's load is filling.
    lent = [aLoad(tile(1, 0)), storeTemp(tile(1, 0))]
    with pytest.raises(RuntimeError, match=f"v{tile(1, 0)} is used"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder(lent), A_REGISTERS)
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder([aLoad(tile(1, 0)), dtvWait(0), storeTemp(tile(1, 0))]),
                                                 A_REGISTERS) == 0


# ---------------------------------------------------------------------------
# The resolver at PGR 3 on synthetic bodies: four copies, copy c reads set c and loads set (c + 3) % 4, and
# the exits run NGLLFirst, NGLL and NLL, which read the sets of the next three unroll indices.
# ---------------------------------------------------------------------------
FOUR_SETS = frozenset(range(16, 80))
B_LOADS = 3


def pgr3Read(read, acc=200):
    """The two K windows of one set, each behind its own tagged wait."""
    return [dtvWait(), mfma(tile(read, 0), acc=acc), *[mfma(tile(read, 0), acc=acc + 8 + 8 * i) for i in range(3)],
            dtvWait(), mfma(tile(read, 1), acc=acc + 40), *[mfma(tile(read, 1), acc=acc + 48 + 8 * i) for i in range(3)]]


def pgr3Loop(read, load):
    """A main-loop copy: the read of set read with the loads of set load and of B behind the first MFMA."""
    body = pgr3Read(read)
    return [*body[:2], *tileLoads(tile(load, 0)), *[ldsLoad() for _ in range(B_LOADS)], *body[2:6],
            *tileLoads(tile(load, 1)), *body[6:]]


def pgr3Preloop():
    """The preloop and its skip segments: DepthU m loads set m behind its B loads, skip m + 1 ends behind them."""
    segments, body = {}, []
    for m, stage in enumerate(("NLL", "NGLL", "NGLLFirst")):
        body = [*body, *[ldsLoad() for _ in range(B_LOADS)], *tileLoads(tile(m, 0)), *tileLoads(tile(m, 1))]
        segments[f"PRELOOP@{stage}"] = list(body)
    return body, segments


def pgr3Bodies(unrollFactor=4):
    full, segments = pgr3Preloop()
    bodies = {"PRELOOP": full, **segments}
    for c in range(unrollFactor):
        bodies[f"MAINLOOP_C{c}"] = pgr3Loop(c, (c + 3) % unrollFactor)
        for j, stage in enumerate(loadFreeStages(3), start=1):
            bodies[f"{stage}_C{c}"] = pgr3Read((c + j) % unrollFactor)
    return bodies


def pgr3Resolved(unrollFactor=4):
    return [name for name in pgr3Bodies(unrollFactor) if name == "PRELOOP" or "_C" in name]


def test_pgr3_counts_agree_with_the_counter_model_on_every_run():
    bodies = pgr3Bodies()
    resolve(bodies, bodyPredecessors(4, 3), FOUR_SETS, resolved=pgr3Resolved())
    expected = modelCounts(bodies, withPrefixes(runtimeSequences(4, 3, 20)))
    # Every body of the loop and of the three exits, two waits each; the preloop has none.
    assert len(expected) == 2 * 4 * 4
    for (name, index), count in expected.items():
        assert bodies[name][index].vlcnt == count, (name, index)


def test_pgr3_a_wait_behind_the_ngll_bodies_still_counts_the_loads_of_the_preloop_segment():
    bodies = pgr3Bodies()
    resolve(bodies, bodyPredecessors(4, 3), FOUR_SETS, resolved=pgr3Resolved())
    # The first NGLL body of copy 3 reads the set the preloop loaded first.  Behind that load the segment has
    # the loads of DepthUs 1 and 2 and three B loads each, which the loop's path has more of.
    first = bodies["NGLLFirst_C3"][0]
    assert first.vlcnt == modelCounts(
        bodies, [["PRELOOP@NGLLFirst", "NGLLFirst_C3"], ["MAINLOOP_C3", "NGLLFirst_C3"]])[("NGLLFirst_C3", 0)]
    assert first.vlcnt < MAX_VMCNT


def test_pgr3_every_run_passes_both_schedule_checks_and_a_count_one_too_large_does_not():
    bodies = pgr3Bodies()
    resolve(bodies, bodyPredecessors(4, 3), FOUR_SETS, resolved=pgr3Resolved())
    for sequence in runtimeSequences(4, 3, 20):
        path = [(name, toModule(name, bodies[name])) for name in sequence]
        assert checkDirectToVgprLoadsRetireBeforeUse(path, FOUR_SETS) > 0
        assert checkDirectToVgprReuseGap(path, FOUR_SETS, 0) >= 0
    # The wait that reads the first-loaded set of the preloop's own run: one more load left in flight races.
    wait = bodies["NLL_C1"][0]
    wait.vlcnt += 1
    sequence = ["PRELOOP@NLL", "NLL_C1"]
    with pytest.raises(RuntimeError, match="has not retired"):
        checkDirectToVgprLoadsRetireBeforeUse([(name, toModule(name, bodies[name])) for name in sequence], FOUR_SETS)


def test_pgr3_without_a_skip_segment_the_count_races_on_that_skip():
    bodies = pgr3Bodies()
    preds = bodyPredecessors(4, 3)
    preds["NGLLFirst_C3"] = ["MAINLOOP_C3"]
    resolve(bodies, preds, FOUR_SETS, resolved=pgr3Resolved())
    # Only the loop's path is counted now, which has more loads behind the producer than the segment.
    segment = ["PRELOOP@NGLLFirst", "NGLLFirst_C3", "NGLL_C3", "NLL_C3"]
    with pytest.raises(RuntimeError, match="has not retired"):
        checkDirectToVgprLoadsRetireBeforeUse([(name, toModule(name, bodies[name])) for name in segment], FOUR_SETS)


def test_pgr3_a_producer_three_bodies_back_is_found_through_the_loop():
    bodies = pgr3Bodies()
    assigned = counts(resolve(bodies, bodyPredecessors(4, 3), FOUR_SETS, resolved=pgr3Resolved()))
    # Copy 0 reads set 0, loaded by copy 1 (set (1 + 3) % 4): three bodies back, behind loads of the bodies between.
    assert assigned[("MAINLOOP_C0", 0)] > 2 * (B_LOADS + 4)


def test_pgr3_the_walk_reaches_a_producer_three_iterations_back_for_other_unroll_factors():
    """With sets (c + 3) % uf and uf >= 4 the set read was loaded three copies earlier, whatever the period."""
    unrollFactor = 5
    bodies = pgr3Bodies(unrollFactor)
    sets = frozenset(range(16, 16 + 16 * unrollFactor))
    resolve(bodies, bodyPredecessors(unrollFactor, 3), sets, resolved=pgr3Resolved(unrollFactor))
    # The preloop loads sets 0..2, so copy 0 reads set 0 and the exits read sets of the next three indices.
    expected = modelCounts(bodies, withPrefixes(runtimeSequences(unrollFactor, 3, 4 * unrollFactor + 4)))
    for (name, index), count in expected.items():
        assert bodies[name][index].vlcnt == count, (name, index)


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


def test_the_count_at_the_six_bit_limit_is_kept():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), *[ldsLoad() for _ in range(63)], dtvWait(),
                              mfma(tile(0, 0))]}
    assigned = counts(resolve(bodies, {"MAINLOOP_C0": []}))
    assert assigned[("MAINLOOP_C0", 65)] == MAX_VMCNT == 63


def test_a_count_beyond_the_six_bit_counter_is_refused_not_clamped():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), *[ldsLoad() for _ in range(70)], dtvWait(),
                              mfma(tile(0, 0))]}
    with pytest.raises(UnschedulableKernelError, match=r"MAINLOOP_C0\[72\].*70 loads in flight.*limit of 63"):
        resolve(bodies, {"MAINLOOP_C0": []})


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


def test_an_untargeted_label_is_walked_straight_through():
    body = [*tileLoads(tile(0, 0)), Label("join", ""), dtvWait(), mfma(tile(0, 0))]
    resolve({"MAINLOOP_C0": body}, {"MAINLOOP_C0": []})
    assert body[-2].vlcnt == 0


def test_a_label_that_a_branch_of_another_body_enters_is_refused():
    bodies = {"MAINLOOP_C0": [*tileLoads(tile(0, 0)), Label("join", ""), dtvWait(), mfma(tile(0, 0))],
              "NLL_C0": [joinBranch()]}
    with pytest.raises(RuntimeError, match="entered from outside"):
        resolve(bodies, {"MAINLOOP_C0": []}, resolved=["MAINLOOP_C0"])


def test_a_label_named_as_a_branch_target_of_the_kernel_is_refused():
    body = [*tileLoads(tile(0, 0)), Label("join", ""), dtvWait(), mfma(tile(0, 0))]
    with pytest.raises(RuntimeError, match="entered from outside"):
        assignExactDtvWaits({"MAINLOOP_C0": body}, {"MAINLOOP_C0": []}, A_REGISTERS, ["MAINLOOP_C0"],
                            branchTargets={Label("join", "").getLabelName()})


def test_a_label_that_a_backward_branch_enters_is_refused():
    body = [*tileLoads(tile(0, 0)), Label("join", ""), ldsLoad(), joinBranch(), dtvWait(), mfma(tile(0, 0))]
    with pytest.raises(RuntimeError, match="backward branch"):
        resolve({"MAINLOOP_C0": body}, {"MAINLOOP_C0": []})


def kernargLoad():
    return SLoadB32(dst=sgpr(78), base=sgpr("KernArgAddress", 2), soffset=0x78, comment="kernarg")


def test_a_scalar_load_between_the_producer_and_the_wait_is_not_counted():
    # s_load is counted by lgkmcnt: counting it as a load behind the producer would let the wait pass too early.
    body = [*tileLoads(tile(0, 0)), ldsLoad(), kernargLoad(), kernargLoad(), dtvWait(), mfma(tile(0, 0))]
    resolve({"MAINLOOP_C0": body}, {"MAINLOOP_C0": []})
    assert body[-2].vlcnt == 1


def test_a_store_between_the_producer_and_the_wait_is_not_counted():
    # Load and store retirement order is not guaranteed, so counting a store would let the wait pass too early.
    store = BufferStoreB128(src=vgpr(100, 4), vaddr=vgpr(1), saddr=sgpr("SrdD", 4), soffset=0,
                            mubuf=MUBUFModifiers(offen=True), comment="store")
    body = [*tileLoads(tile(0, 0)), ldsLoad(), store, dtvWait(), mfma(tile(0, 0))]
    resolve({"MAINLOOP_C0": body}, {"MAINLOOP_C0": []})
    assert body[-2].vlcnt == 1


def test_the_retire_check_does_not_count_a_scalar_load_as_a_vmem_op_in_flight():
    # vmcnt(1) leaves only the B load behind the tile in flight; vmcnt(2) leaves the tile's last load there too, which
    # a counted s_load would hide.
    body = [*tileLoads(tile(0, 0)), ldsLoad(), kernargLoad(), dtvWait(1), mfma(tile(0, 0))]
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS) == 1
    body = [*tileLoads(tile(0, 0)), ldsLoad(), kernargLoad(), dtvWait(2), mfma(tile(0, 0))]
    with pytest.raises(RuntimeError, match="has not retired"):
        checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS)


def joinBranch():
    return SCBranchSCC1(labelName=Label("join", "").getLabelName(), comment="skip")


def test_a_label_that_only_a_branch_over_load_free_code_enters_is_walked_through():
    body = [*tileLoads(tile(0, 0)), ldsLoad(), joinBranch(), VMovB32(dst=vgpr(120), src=0, comment="valu"),
            Label("join", ""), dtvWait(), mfma(tile(0, 0))]
    resolve({"MAINLOOP_C0": body}, {"MAINLOOP_C0": []})
    assert body[-2].vlcnt == 1


def test_a_label_that_a_branch_over_a_load_enters_counts_the_fewest_over_both_paths():
    body = [*tileLoads(tile(0, 0)), joinBranch(), ldsLoad(), Label("join", ""), dtvWait(), mfma(tile(0, 0))]
    resolve({"MAINLOOP_C0": body}, {"MAINLOOP_C0": []})
    # The path that takes the branch has no load behind the tile, the other has the B load.
    assert body[-2].vlcnt == 0


def skippingBody():
    return [*tileLoads(tile(0, 0)), joinBranch(), biasLoad(), Label("join", ""), dtvWait(), mfma(tile(0, 0))]


def test_a_load_skipping_branch_outside_the_preloop_is_refused():
    with pytest.raises(AssertionError, match="MAINLOOP_C0: a load-skipping branch outside the preloop"):
        LogicalScheduler._checkLoadSkippingOnlyInPreloop({"MAINLOOP_C0": skippingBody()})


def test_a_load_skipping_branch_in_a_preloop_segment_or_no_such_branch_is_allowed():
    LogicalScheduler._checkLoadSkippingOnlyInPreloop({"PRELOOP": skippingBody()})
    LogicalScheduler._checkLoadSkippingOnlyInPreloop({"PRELOOP@TAIL": skippingBody()})
    LogicalScheduler._checkLoadSkippingOnlyInPreloop({"MAINLOOP_C0": loopBody(0, 1)})


def test_a_load_skipping_branch_in_a_fused_arm_is_allowed_but_not_in_the_plain_nll():
    LogicalScheduler._checkLoadSkippingOnlyInPreloop({"NLL_C2_FUSED": skippingBody()})
    with pytest.raises(AssertionError, match="NLL_C2: a load-skipping branch outside the preloop"):
        LogicalScheduler._checkLoadSkippingOnlyInPreloop({"NLL_C2": skippingBody()})


def labelName(name):
    return Label(name, "").getLabelName()


def biasTypeChain(typeBlocks):
    """The hoist's run-time bias type: a label per type that skips to the next type and a block per type.

    Every block ends in a branch to the end label, which also is the target of the last type's test, so a path
    that matches no type enters it with none of the blocks.
    """
    chain = []
    for i, block in enumerate(typeBlocks):
        following = f"HoistLoad_Bias{i + 1}" if i + 1 < len(typeBlocks) else "HoistLoad_Bias_End"
        chain += [Label(f"HoistLoad_Bias{i}", ""),
                  SCBranchSCC1(labelName=labelName(following), comment="not this type"),
                  *block, SBranch(labelName=labelName("HoistLoad_Bias_End"), comment="done")]
    return chain + [Label("HoistLoad_Bias_End", "")]


def hoistPreloop(typeBlocks):
    """The preloop prefetch, the bias-type chain behind it and an A wait for the first window."""
    head = [*[ldsLoad() for _ in range(3)], *tileLoads(tile(0, 0)), *tileLoads(tile(0, 1))]
    return head, biasTypeChain(typeBlocks), [dtvWait(), mfma(tile(0, 0))]


def test_a_bias_type_chain_counts_the_fewest_loads_over_its_three_paths():
    head, chain, tail = hoistPreloop([[biasLoad()], [biasLoad()]])
    body = [*head, *chain, *tail]
    resolve({"PRELOOP": body}, {"PRELOOP": []})
    # The type paths issue one bias load, the path that matches no type none, and the B tile's loads follow the tile.
    paths = [[*head, biasLoad(), *tail], [*head, biasLoad(), *tail], [*head, *tail]]
    registers = aSources(tail[1])
    modelled = [largestRetiringCount(path, len(path) - 2, registers) for path in paths]
    assert modelled == [3, 3, 2]
    assert body[-2].vlcnt == min(modelled)
    # A linear walk of the chain counts both bias loads.
    assert largestRetiringCount(body, len(body) - 2, registers) == 4


def test_a_producer_that_only_one_path_of_a_bias_type_chain_issues_is_an_error():
    body = [ldsLoad(), *biasTypeChain([tileLoads(tile(0, 0)), [biasLoad()]]), dtvWait(), mfma(tile(0, 0))]
    with pytest.raises(RuntimeError, match="no load writes"):
        resolve({"PRELOOP": body}, {"PRELOOP": []})


def test_a_chain_of_one_type_and_a_load_free_diamond_keep_the_straight_count():
    # With one type the hoist emits no labels; a load-free diamond is walked straight through.
    head, chain, tail = hoistPreloop([[biasLoad()]])
    body = [*head, biasLoad(), joinBranch(), VMovB32(dst=vgpr(120), src=0, comment="valu"), Label("join", ""), *tail]
    resolve({"PRELOOP": body}, {"PRELOOP": []})
    assert body[-2].vlcnt == 3


def test_a_walk_through_a_chain_reaches_the_producers_of_an_earlier_body():
    head, chain, tail = hoistPreloop([[biasLoad()], [biasLoad()]])
    bodies = {"PRELOOP": [*head, *chain], "MAINLOOP_C0": [dtvWait(), mfma(tile(0, 0))]}
    resolve(bodies, {"PRELOOP": [], "MAINLOOP_C0": ["PRELOOP"]}, resolved=["MAINLOOP_C0"])
    assert bodies["MAINLOOP_C0"][0].vlcnt == 2


def longBranchTo(name):
    """The 32-bit conditional branch a PostLoopStoreInNll preloop uses, as its instructions."""
    branch = SCLongBranchScc1(Label(name, ""), ContinuousRegister(4, 3), f"NoBranch_{name}", f"Positive_{name}", 1,
                              "skip")
    return list(branch.flatitems())


def test_a_32_bit_branch_ends_the_skip_segment_at_its_s_setpc():
    body = [*preloop(), *longBranchTo("SkipToNLL"), ldsLoad()]
    segment = truncateAfterBranch(body, "SkipToNLL")
    assert segment == body[:-2]
    assert type(segment[-1]).__name__ == "SSetPCB64" and not [inst for inst in segment if isinstance(inst, Label)]


def test_a_skipped_32_bit_branch_does_not_stop_the_walk_through_the_preloop():
    bodies = {"PRELOOP": [*tileLoads(tile(0, 0)), *longBranchTo("SkipToNLL"), ldsLoad(), ldsLoad()],
              "NLL_C0": [dtvWait(), mfma(tile(0, 0))]}
    resolve(bodies, {"PRELOOP": [], "NLL_C0": ["PRELOOP"]}, resolved=["NLL_C0"])
    assert bodies["NLL_C0"][0].vlcnt == 2


def namedAMfma():
    return MXMFMAInstruction(
        instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
        acc=vgpr(60, 8), a=vgpr("ValuA", 8), b=vgpr(80, 8), acc2=vgpr(60, 8), mxsa=vgpr(3), mxsb=vgpr(7),
        vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment="MFMA")


def namedLoad():
    return BufferLoadB128(dst=vgpr("ValuA", 4), vaddr=vgpr(1), saddr=sgpr("SrdA", 4), soffset=0,
                          mubuf=MUBUFModifiers(offen=True), comment="A load")


@pytest.mark.parametrize("check", [
    lambda body: checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS),
    lambda body: checkDirectToVgprReuseGap(runOrder(body), A_REGISTERS, DTV_MIN_MFMA_GAP),
    lambda body: checkDirectToVgprKeepsLiveA(runOrder(body), A_REGISTERS),
])
def test_the_checks_refuse_a_named_vgpr_in_an_a_load_or_an_mfma_a_operand(check):
    with pytest.raises(RuntimeError, match="a buffer load writes a named vgpr"):
        check([namedLoad(), dtvWait(), mfma(tile(0, 0))])
    with pytest.raises(RuntimeError, match="an MFMA reads a named vgpr as A"):
        check([*tileLoads(tile(0, 0)), dtvWait(), namedAMfma()])


def test_the_checks_accept_a_named_vgpr_outside_the_a_operand():
    body = [*tileLoads(tile(0, 0)), VMovB32(dst=vgpr(120), src=vgpr("Serial"), comment="serial"), dtvWait(),
            mfma(tile(0, 0))]
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS) == 1
    assert checkDirectToVgprKeepsLiveA(runOrder(body), A_REGISTERS) == 1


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
def fakeScheduler(unroll, pgr, labels, fusedArms=None):
    fake = SimpleNamespace(unroll_factor=unroll, config=SimpleNamespace(pgr=pgr), _regionLabels=set(labels),
                           _fusedExitArms=fusedArms or {})
    fake._dtv_regions = lambda module: LogicalScheduler._dtv_regions(fake, module)
    fake._dtvRequiredRegions = lambda: LogicalScheduler._dtvRequiredRegions(fake)
    return fake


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


def test_paths_of_a_four_copy_pgr3_loop_run_both_ngll_bodies_and_enter_each_from_its_own_segment():
    names = ["PRELOOP", "PRELOOP@NLL", "PRELOOP@NGLL", "PRELOOP@NGLLFirst"] + [
        f"{kind}_C{c}" for kind in ("MAINLOOP", "NGLLFirst", "NGLL", "NLL") for c in range(4)]
    fake = fakeScheduler(4, 3, names)
    paths = [[name for name, _ in path] for path in
             LogicalScheduler._dtvPaths(fake, {name: object() for name in names})]
    for c in range(4):
        mains = [f"MAINLOOP_C{k}" for k in range(4)]
        exits = [f"NGLLFirst_C{c}", f"NGLL_C{c}", f"NLL_C{c}"]
        assert mains * 2 + mains[:c + 1] + exits in paths
        assert ["PRELOOP"] + mains[:c + 1] + exits in paths
    # (c + j) % 4 == 0 for the j-th stage: NGLLFirst (j = 1) at copy 3, NGLL (j = 2) at copy 2, NLL (j = 3) at 1.
    assert ["PRELOOP@NGLLFirst", "NGLLFirst_C3", "NGLL_C3", "NLL_C3"] in paths
    assert ["PRELOOP@NGLL", "NGLL_C2", "NLL_C2"] in paths
    assert ["PRELOOP@NLL", "NLL_C1"] in paths
    assert len([path for path in paths if path[0].startswith("PRELOOP@")]) == 3


def fusedFake(unroll, pgr, names):
    """A scheduler whose every exit copy has fused arms, the NLL one a loop part and a store part."""
    arms = {}
    for c in range(unroll):
        if pgr >= 2:
            arms[fusedArmName("NGLL", c)] = [toModule("woven", [dtvWait(), mfma(tile(0, 0))])]
        arms[fusedArmName("NLL", c)] = [toModule("woven", [dtvWait(), mfma(tile(0, 0))]), toModule("store", [biasLoad()])]
    return fakeScheduler(unroll, pgr, names, arms)


def test_the_fused_arms_are_resolved_regions_whose_body_is_the_loop_part_and_the_store():
    names = ["PRELOOP", "MAINLOOP_C0", "NGLL_C0", "NLL_C0"]
    fake = fusedFake(1, 2, names)
    module = toModule("all", [toModule(name, [mfma(tile(0, 0))]) for name in names])
    bodies = LogicalScheduler._dtv_bodies(fake, module)
    assert {"NGLL_C0_INIT", "NLL_C0_FUSED"} <= bodies.keys()
    assert [type(inst).__name__ for inst in flattenBody(bodies["NLL_C0_FUSED"])] == [
        "SWaitCntEx", "MXMFMAInstruction", "BufferLoadB128"]


def test_a_missing_fused_arm_of_a_fused_kernel_is_refused():
    names = ["PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NGLL_C0", "NGLL_C1", "NLL_C0", "NLL_C1"]
    fake = fusedFake(2, 2, names)
    del fake._fusedExitArms["NLL_C1_FUSED"]
    module = toModule("all", [toModule(name, [mfma(tile(0, 0))]) for name in names])
    with pytest.raises(RuntimeError, match=r"expect the regions \['NLL_C1_FUSED'\]"):
        LogicalScheduler._dtv_bodies(fake, module)


def test_the_required_regions_of_a_fused_kernel_add_the_arms_of_each_stage_that_has_them():
    assert LogicalScheduler._dtvRequiredRegions(fusedFake(2, 1, [])) == [
        "PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C0", "NLL_C1", "NLL_C0_FUSED", "NLL_C1_FUSED"]
    required = LogicalScheduler._dtvRequiredRegions(fusedFake(2, 2, []))
    assert required[-4:] == ["NGLL_C0_INIT", "NGLL_C1_INIT", "NLL_C0_FUSED", "NLL_C1_FUSED"]


def test_paths_of_a_fused_pgr2_loop_run_the_arms_in_pairs():
    names = ["PRELOOP", "PRELOOP@NLL", "PRELOOP@NGLL", "MAINLOOP_C0", "NGLL_C0", "NLL_C0", "NGLL_C0_INIT",
             "NLL_C0_FUSED"]
    fake = fusedFake(1, 2, names)
    paths = [[name for name, _ in path] for path in
             LogicalScheduler._dtvPaths(fake, {name: object() for name in names})]
    assert ["MAINLOOP_C0"] * 3 + ["NGLL_C0", "NLL_C0"] in paths
    assert ["MAINLOOP_C0"] * 3 + ["NGLL_C0_INIT", "NLL_C0_FUSED"] in paths
    assert ["PRELOOP@NGLL", "NGLL_C0_INIT", "NLL_C0_FUSED"] in paths
    assert ["PRELOOP@NLL", "NLL_C0_FUSED"] in paths and ["PRELOOP@NLL", "NLL_C0"] in paths
    # The two guards are one test, so an INIT arm is never followed by the plain NLL.
    assert not any("NGLL_C0_INIT" in path and path[-1] == "NLL_C0" for path in paths)
    assert not any("NGLL_C0" in path and path[-1] == "NLL_C0_FUSED" for path in paths)


def test_a_tagged_wait_outside_the_resolved_regions_is_refused():
    fake = fakeScheduler(1, 1, ["TAILLOOP"])
    module = toModule("all", [toModule("TAILLOOP", [dtvWait(), mfma(tile(0, 0))])])
    with pytest.raises(RuntimeError, match="no wait resolver"):
        LogicalScheduler._dtv_bodies(fake, module)


def test_a_missing_region_is_refused():
    fake = fakeScheduler(2, 1, ["PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C0"])
    module = toModule("all", [toModule(name, [mfma(tile(0, 0))])
                              for name in ("PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C0")])
    with pytest.raises(RuntimeError, match=r"expect the regions \['NLL_C1'\]"):
        LogicalScheduler._dtv_bodies(fake, module)


def test_the_required_regions_follow_the_pgr():
    assert LogicalScheduler._dtvRequiredRegions(fakeScheduler(2, 1, [])) == [
        "PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1", "NLL_C0", "NLL_C1"]
    assert "NGLL_C0" in LogicalScheduler._dtvRequiredRegions(fakeScheduler(1, 2, []))


def test_a_region_emitted_twice_is_refused():
    fake = fakeScheduler(1, 1, ["NLL_C0"])
    module = toModule("all", [toModule("NLL_C0", [mfma(tile(0, 0))]), toModule("NLL_C0", [mfma(tile(0, 0))])])
    with pytest.raises(RuntimeError, match="emitted 2 times"):
        LogicalScheduler._dtv_bodies(fake, module)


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
# The tail loop.  The first tests use a tail with A tiles of its own (the main set of window w is v[tile(0, w)],
# the tail's is v[TAIL_BASE + 8 w], clear of the accumulators and B) to exercise the checks on disjoint registers;
# the generated kernels reuse the main sets, which the tests that follow model.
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


def reusingTail():
    """The tail that loads window 0 into the main loop's own set of that window, behind the NLL."""
    return [ldsLoad(), *tileLoads(tile(0, 0)), plainWait(0), mfma(tile(0, 0))]


def spacedNll(gap):
    """An NLL whose last read of the window 0 set is followed by gap MFMAs on other registers."""
    return [dtvWait(0), mfma(tile(0, 0)), *[mfma(tile(0, 1), acc=100 + 8 * i) for i in range(gap)]]


def test_a_tail_that_reuses_the_main_set_passes_once_the_gap_to_the_last_nll_read_is_met():
    checkTail(reusingTail(), spacedNll(DTV_MIN_MFMA_GAP))


def test_a_tail_that_reuses_the_main_set_too_soon_after_the_nll_drops_the_kernel():
    with pytest.raises(UnschedulableKernelError, match="below"):
        checkTail(reusingTail(), spacedNll(DTV_MIN_MFMA_GAP - 1))


def test_a_reusing_tail_is_held_to_the_gap_on_every_entry_path():
    with pytest.raises(UnschedulableKernelError, match="below"):
        checkTail(reusingTail(), spacedNll(DTV_MIN_MFMA_GAP), spacedNll(1))


def test_a_reusing_tail_must_not_load_into_a_set_with_a_load_still_in_flight():
    # The entry's own load into the set has no wait behind it: the drain of the tail comes after the tail's load.
    entry = [*tileLoads(tile(0, 0)), mfma(tile(0, 1))]
    with pytest.raises(RuntimeError, match="while the A load that fills it has not retired"):
        checkTail(reusingTail(), entry)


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
    skip = SCBranchSCC1(labelName=Label("SkipPreloopGR", "").getLabelName(), comment="K < DepthU")
    body = [skip, *preloop(), Label("SkipPreloopGR", ""), mfma(100)]
    return body + ([SCBranchSCC1(labelName=Label("SkipToEnd", "").getLabelName(), comment="tail only")]
                   if jump else []) + [dtvWait(), mfma(tile(0, 0))]


def test_the_skip_gr_label_is_a_join_only_the_tail_branch_leaves():
    # The tail-only entry skips the prefetch, so the label cannot reach the main loop when the branch follows it.
    bodies = {"PRELOOP": skipGrPreloop()}
    resolve(bodies, {"PRELOOP": []})
    # The two loads of the second tile follow the producer of the first.
    assert bodies["PRELOOP"][-2].vlcnt == 2


def test_the_skip_gr_label_without_the_tail_branch_is_still_a_join():
    # The path that skips the prefetch loads has no producer of the tile.
    with pytest.raises(RuntimeError, match="no load writes"):
        resolve({"PRELOOP": skipGrPreloop(jump=False)}, {"PRELOOP": []})


def test_the_tail_entry_segment_of_the_preloop_runs_from_the_skip_label_to_the_branch():
    body = skipGrPreloop()
    segment = preloopTailSegment(body)
    assert segment[0] is body[len(preloop()) + 1]
    assert isinstance(segment[-1], SCBranchSCC1)
    assert not [inst for inst in segment if isinstance(inst, BufferLoadB128)]
    with pytest.raises(RuntimeError, match="expected one label_SkipPreloopGR"):
        preloopTailSegment(preloop())


# ---------------------------------------------------------------------------
# The load-skipping runs of a body, the paths the checks hold the preloop to.
# ---------------------------------------------------------------------------
def biasLoadsIn(run):
    biasRegisters = frozenset(range(100, 104))
    return sum(1 for inst in run if isinstance(inst, BufferLoadB128) and loadRegisters(inst) == biasRegisters)


def test_a_body_with_no_load_skipping_branch_is_one_run():
    body = skipGrPreloop() + [joinBranch(), VMovB32(dst=vgpr(120), src=0, comment="valu"), Label("join", "")]
    assert loadSkippingRuns(body) == [body]
    assert loadSkippingRuns([]) == [[]]


def test_a_bias_type_chain_is_a_run_per_type_and_one_for_no_type():
    head, chain, tail = hoistPreloop([[biasLoad()], [biasLoad()]])
    runs = loadSkippingRuns([*head, *chain, *tail])
    assert sorted(biasLoadsIn(run) for run in runs) == [0, 1, 1]
    for run in runs:
        assert run[:len(head)] == head and run[-len(tail):] == tail
    # The first type's run jumps over the second type's label, the other two run through it.
    labels = sorted((sum(isinstance(inst, Label) for inst in run), biasLoadsIn(run)) for run in runs)
    assert labels == [(2, 1), (3, 0), (3, 1)]


def test_a_branch_to_the_tail_only_join_never_forks():
    body = skipGrPreloop()
    assert loadSkippingRuns(body) == [body]


def test_an_unconditional_branch_over_a_load_always_jumps():
    body = [SBranch(labelName=labelName("join"), comment="skip"), ldsLoad(), Label("join", ""), biasLoad()]
    assert loadSkippingRuns(body) == [[body[0], body[2], body[3]]]


def test_a_conditional_branch_over_a_load_gives_the_run_with_and_the_run_without_it():
    body = [joinBranch(), ldsLoad(), Label("join", ""), biasLoad()]
    taken, notTaken = loadSkippingRuns(body)
    assert taken == [body[0], body[2], body[3]] and notTaken == body


def test_a_32_bit_branch_and_a_branch_out_of_the_body_are_not_taken():
    long = [*longBranchTo("join"), ldsLoad(), Label("join", ""), biasLoad()]
    assert loadSkippingRuns(long) == [long]
    out = [SCBranchSCC1(labelName=labelName("elsewhere"), comment="out"), ldsLoad(), biasLoad()]
    assert loadSkippingRuns(out) == [out]


def test_the_retire_check_on_the_runs_of_a_bias_type_chain_refuses_the_count_a_linear_walk_accepts():
    head, chain, tail = hoistPreloop([[biasLoad()], [biasLoad()]])
    body = [*head, *chain, *tail]
    resolve({"PRELOOP": body}, {"PRELOOP": []})
    assert checkRuns(body) == 3
    # Both bias loads are counted behind the tile by a linear walk, so one more would pass it.
    body[-2].vlcnt += 1
    assert checkDirectToVgprLoadsRetireBeforeUse(runOrder(body), A_REGISTERS) == 1
    with pytest.raises(RuntimeError, match="has not retired"):
        checkRuns(body)


def checkRuns(body):
    """The retire check on every run of body, as the scheduler runs it: the number of A MFMAs it checked."""
    return sum(checkDirectToVgprLoadsRetireBeforeUse([("PRELOOP", _BodySequence("PRELOOP", run))], A_REGISTERS)
               for run in loadSkippingRuns(body))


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
        # A PostLoopStoreInNll kernel leaves through the s_setpc_b64 of a 32-bit branch instead of the short one.
        if line.startswith(("s_cbranch_scc1 label_ExitC", "s_cbranch_scc0 label_LoopBeginL")) or (
                line.startswith("s_setpc_b64") and "branch to label_ExitC" in line):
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
@pytest.mark.parametrize("pgr", [1, 2, 3])
@pytest.mark.parametrize("scaleFree", [None, 32], ids=["scale-1001", "scale-1020"])
@pytest.mark.usefixtures("restoreGlobals")
def test_generated_kernel_counts_its_a_waits_and_never_drains_in_the_loop(scaleFree, pgr, algorithm):
    problemType = {"SwizzleTensorA": True}
    if scaleFree:
        problemType["MXBlockFreeA"] = scaleFree
    params = dict(_PARAMS, PrefetchGlobalRead=pgr, GlobalSplitUAlgorithm=algorithm)
    result = _codegenResult(_MI, [32, 4, 1], problemType, params)
    assert result.err == 0
    assert ("MXAE8B32x32" in result.src) == bool(scaleFree), "the A scale must be 2D exactly in the scale-1020 cases"
    # Only SingleBuffer at PGR 2 fuses the store; the fused arms of that kernel are in the tests below.
    fuses = pgr == 2 and algorithm == "SingleBuffer"
    assert ("NLL_C0_FUSED start" in result.src) == ("NGLL_C0_INIT start" in result.src) == fuses
    copies = loopCopies(result.src)
    # The PGR 2 loop unrolls to six copies and the PGR 3 loop to four, each with both NGLL bodies behind an exit.
    assert len(copies) == {1: 2, 2: 6, 3: 4}[pgr]
    assert all(f"{stage}_C{c} start" in result.src for stage in loadFreeStages(pgr) for c in range(len(copies)))
    assert ("NGLLFirst_C0 start" in result.src) == (pgr == 3)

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


_HOIST_EPILOGUE = {"UseBias": 1, "BiasDataTypeList": ["s", "b"], "Activation": True,
                   "ActivationType": "hipblaslt_all", "ActivationHPA": True, "UseScaleAlphaVec": 1,
                   "UseScaleAB": "Scalar"}


def preloopWays(src):
    """The preloop events up to the loop, one list per way through the hoisted bias-type chain.

    The ways are the f32 block, the bf16 block and neither, which no real bias type takes.
    """
    lines = src.splitlines()
    # With the scale prologue behind the stage-0 A/B loads, the K < DepthU skip enters at the scale set-up.
    skips = ("s_cbranch_scc1 label_PreloopScaleSetup",
             "s_cbranch_scc1 label_SkipPreloopGR")
    start = next(max(i for i, line in enumerate(lines) if line.startswith(skip))
                 for skip in skips if any(line.startswith(skip) for line in lines))
    at = {name: lines.index(f"label_{name}:") for name in
          ("HoistLoad_Biasf32", "HoistLoad_Biasbf16", "HoistLoad_Bias_End", "LoopBeginL")}
    head = parseEvents(lines[start:at["HoistLoad_Biasf32"]])
    blocks = [parseEvents(lines[at["HoistLoad_Biasf32"]:at["HoistLoad_Biasbf16"]]),
              parseEvents(lines[at["HoistLoad_Biasbf16"]:at["HoistLoad_Bias_End"]]), []]
    tail = parseEvents(lines[at["HoistLoad_Bias_End"]:at["LoopBeginL"]])
    return [head + block + tail for block in blocks]


@pytest.mark.parametrize("pgr", [1, 3])
@pytest.mark.usefixtures("restoreGlobals")
def test_generated_kernel_with_hoisted_epilogue_loads_counts_its_a_waits_over_every_bias_type(pgr):
    params = dict(_PARAMS, PrefetchGlobalRead=pgr, StreamK=3, StreamKForceDPOnly=1, GlobalSplitU=0,
                  GlobalSplitUAlgorithm="MultipleBuffer", AssertSummationElementMultiple=128)
    result = _codegenResult(_MI, [32, 4, 1], dict(_HOIST_EPILOGUE, SwizzleTensorA=True), params)
    assert result.err == 0
    assert "Hoisted epilogue loads" in result.src and "label_HoistLoad_Bias_End:" in result.src
    ways = preloopWays(result.src)
    copies = loopCopies(result.src)
    # The first copy follows the preloop or the loop's back edge, and its A waits walk back through the hoist.
    first, back = copies[0], [event for copy in copies * 3 for event in copy]
    checked, tighter = 0, 0
    for at, event in enumerate(first):
        if event[0] != "wait" or not event[2]:
            continue
        viaPreloop = [modelWaitCount(way + first, len(way) + at) for way in ways]
        expected = min(*viaPreloop, modelWaitCount(back + first, len(back) + at))
        assert event[1] == expected, at
        checked += 1
        # Only the way that matches no bias type can have one load less behind the producer.
        tighter += viaPreloop[2] < min(viaPreloop[:2])
    assert checked == 2
    assert tighter > 0


# ---------------------------------------------------------------------------
# The fused arms of real PostLoopStoreInNll kernels.
# ---------------------------------------------------------------------------
def regionLines(src, first, last):
    """The asm lines from the line holding first up to (not including) the next line holding last."""
    lines = src.splitlines()
    begin = next(i for i, line in enumerate(lines) if first in line)
    end = next(i for i in range(begin + 1, len(lines)) if last in lines[i])
    return lines[begin:end]


@pytest.fixture
def fusedRun(monkeypatch):
    """Records the paths of _dtvPaths and the paths the retire check ran on."""
    record = {"paths": [], "retired": [], "tail": []}
    realPaths, realResolve = LogicalScheduler._dtvPaths, LogicalScheduler._resolveAndCheckDtvWaits

    def paths(self, bodies):
        found = realPaths(self, bodies)
        record["paths"] = [[name for name, _ in path] for path in found]
        return found

    def resolveAndCheck(self, module):
        realResolve(self, module)
        record["tail"] = [[name for name, _ in path] for path in self._dtvTailEntryPaths]
        record["arms"] = {label: flattenBody(_BodySequence(label, modules))
                          for label, modules in self._fusedExitArms.items()}

    from tensilelite.Components.Subtile import ScheduleChecks
    realRetire = ScheduleChecks.checkDirectToVgprLoadsRetireBeforeUse

    def retire(bodies, aRegisters):
        record["retired"].append([name for name, _ in bodies])
        return realRetire(bodies, aRegisters)

    monkeypatch.setattr(LogicalScheduler, "_dtvPaths", paths)
    monkeypatch.setattr(LogicalScheduler, "_resolveAndCheckDtvWaits", resolveAndCheck)
    monkeypatch.setattr(ScheduleChecks, "checkDirectToVgprLoadsRetireBeforeUse", retire)
    return record


@pytest.mark.usefixtures("restoreGlobals")
@pytest.mark.parametrize("plr, hasTail", [(1, False), (2, True)], ids=["plr1-no-tail", "plr2-tail"])
@pytest.mark.parametrize("scaleFree", [None, 32], ids=["scale-1001", "scale-1020"])
def test_generated_fused_kernel_counts_the_waits_of_its_arms_and_checks_their_paths(
        fusedRun, scaleFree, plr, hasTail):
    problemType = {"SwizzleTensorA": True}
    if scaleFree:
        problemType["MXBlockFreeA"] = scaleFree
    params = dict(_PARAMS, PrefetchGlobalRead=2, PrefetchLocalRead=plr, GlobalSplitUAlgorithm="SingleBuffer",
                  PostLoopStoreInNll=True, AssertSummationElementMultiple=128 if hasTail else 256)
    result = _codegenResult(_MI, [32, 4, 1], problemType, params)
    assert result.err == 0 and "_PLSIN1_" in result.src
    assert ("MXAE8B32x32" in result.src) == bool(scaleFree), "the A scale must be 2D exactly in the scale-1020 cases"
    uf = 6
    # Both arms of every exit copy are emitted and none is left with the placeholder count of its tagged wait.
    for c in range(uf):
        assert f"NGLL_C{c}_INIT start" in result.src and f"NLL_C{c}_FUSED start" in result.src
        assert fusedRun["arms"][f"NGLL_C{c}_INIT"] and fusedRun["arms"][f"NLL_C{c}_FUSED"]
    assert "counted once scheduled" not in result.src
    tagged = [inst for body in fusedRun["arms"].values() for inst in body if isinstance(inst, SWaitCntEx) and inst.isDtvA]
    assert len(tagged) == 2 * 2 * uf and all("loads may stay in flight" in inst.comment for inst in tagged)
    # The arms run in pairs, and the retire check saw every pair after the loop.
    for c in range(uf):
        pair = [fusedArmName("NGLL", c), fusedArmName("NLL", c)]
        assert any(path[-2:] == pair for path in fusedRun["paths"])
        assert any(path[-2:] == pair for path in fusedRun["retired"])
    # The fused arm is no-tail: only a plain NLL enters the tail.
    assert bool(fusedRun["tail"]) is hasTail
    assert all(re.fullmatch(r"NLL_C\d+", path[-1]) or path[-1] == "PRELOOP@TAIL" for path in fusedRun["tail"])
    # The tail runs behind the NLL of every exit copy, so each one is a path its checks must hold on.
    assert not hasTail or {f"NLL_C{c}" for c in range(uf)} <= {path[-1] for path in fusedRun["tail"]}


@pytest.mark.usefixtures("restoreGlobals")
@pytest.mark.parametrize("scaleFree", [None, 32], ids=["scale-1001", "scale-1020"])
def test_generated_fused_arms_wait_as_the_counter_model_does_on_the_asm(scaleFree):
    problemType = {"SwizzleTensorA": True}
    if scaleFree:
        problemType["MXBlockFreeA"] = scaleFree
    params = dict(_PARAMS, PrefetchGlobalRead=2, GlobalSplitUAlgorithm="SingleBuffer", PostLoopStoreInNll=True)
    result = _codegenResult(_MI, [32, 4, 1], problemType, params)
    assert result.err == 0
    assert ("MXAE8B32x32" in result.src) == bool(scaleFree), "the A scale must be 2D exactly in the scale-1020 cases"
    copies = loopCopies(result.src)
    steady = [event for copy in copies * 2 for event in copy]
    checked = 0
    # Exits from the copies no preloop skip enters: the loop is the only way in, so the model needs no other path.
    for c in range(len(copies) - 2):
        init = parseEvents(regionLines(result.src, f"NGLL_C{c}_INIT start", f"NGLL_C{c}_INIT end"))
        fused = parseEvents(regionLines(result.src, f"NLL_C{c}_FUSED start", f"label_NLL_C{c}_PlainNLL:"))
        events = steady + [event for copy in copies[:c + 1] for event in copy] + init + fused
        for at in range(len(events) - len(init) - len(fused), len(events)):
            if events[at][0] != "wait" or not events[at][2]:
                continue
            assert events[at][1] == modelWaitCount(events, at), (c, at)
            checked += 1
    assert checked == 2 * 2 * (len(copies) - 2)


def guardedPgr3Preloop():
    """MT0, the NoMT1 guard, MT1, the OnlyMT1 guard, MT2 and the three wait paths of a PGR3 preloop."""
    return [ldsLoad(), SCBranchSCC1(labelName=labelName("SubtilePreloopNoMT1"), comment="skip"), ldsLoad(),
            SCBranchSCC1(labelName=labelName("SubtilePreloopOnlyMT1"), comment="skip"), ldsLoad(),
            SWaitCnt(vlcnt=2, comment="all"), SBranch(labelName=labelName("SubtilePreloopWaitDone"), comment="join"),
            Label("SubtilePreloopOnlyMT1", ""), SWaitCnt(vlcnt=1, comment="mt1"),
            SBranch(labelName=labelName("SubtilePreloopWaitDone"), comment="join"),
            Label("SubtilePreloopNoMT1", ""), SWaitCnt(vlcnt=0, comment="none"),
            Label("SubtilePreloopWaitDone", ""), VMovB32(dst=vgpr(120), src=0, comment="after")]


def loadsIn(run):
    return sum(isinstance(inst, BufferLoadB128) for inst in run)


def test_each_route_out_of_a_guarded_pgr3_preloop_runs_only_the_stages_it_issues():
    runs = preloopWaitRuns(guardedPgr3Preloop())
    assert {stage: loadsIn(run) for stage, run in runs.items()} == {"NLL": 1, "NGLL": 2, "NGLLFirst": 3}
    for run in runs.values():
        assert not any(isinstance(inst, Label) for inst in run)
    assert [inst.vlcnt for inst in runs["NGLL"] if isinstance(inst, SWaitCnt)] == [1]
    assert [inst.vlcnt for inst in runs["NLL"] if isinstance(inst, SWaitCnt)] == [0]
    assert [inst.vlcnt for inst in runs["NGLLFirst"] if isinstance(inst, SWaitCnt)] == [2]


def test_a_preloop_without_the_pgr3_guards_has_no_wait_runs():
    assert preloopWaitRuns(skipGrPreloop()) == {}
