# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Characterization tests for ``Components.LoopModel.Emit``.

The module is the fork between GIR and the legacy scaffold: it decides which
GIR block each scaffold site emits, with which op kinds, and what the scaffold
accumulates alongside. It owns no codegen of its own -- every emit goes through
``girEmitStage`` -- so the tests stub that seam and the cached program, and
assert the sequence of (phase, kinds) the module asks for. That sequence is the
behavior; the instructions behind it belong to ``GirToRocisa``.
"""

import pytest

from tensilelite.Components.LoopModel import Emit


class _States:
    def __init__(self, numItersPLR=2, subTileIdx=0, doShadowInit=1):
        self.numItersPLR = numItersPLR
        self.SubTileIdx = subTileIdx
        self.doShadowInit = doShadowInit


class _Codes:
    def __init__(self, perIterLocalWrite=None):
        self.perIterLocalWrite = perIterLocalWrite or []


class _Writer:
    """Records the scaffold calls Emit makes around each GIR stage."""

    def __init__(self, numItersPLR=2, perIterLocalWrite=None):
        self.states = _States(numItersPLR)
        self.codes = _Codes(perIterLocalWrite)
        self.calls = []

    def openPrefetchGlobalRead2orMore(self, kernel, tPA, tPB, gen):
        self.calls.append(("open", gen))
        return f"open{gen}"

    def closePrefetchGlobalRead2orMore(self, kernel, tPA, tPB, idxPgr):
        self.calls.append(("close", idxPgr))
        return f"close{idxPgr}"


class _Module:
    """Stand-in for rocisa Module: records what was added, in order."""

    def __init__(self):
        self.added = []

    def add(self, item):
        self.added.append(item)
        return item

    def count(self):
        return len(self.added)


def _kernel(**over):
    kernel = {
        "UseLoopModel": True,
        "HalfPLR": 0,
        "PrefetchGlobalRead": 2,
        "LoopIters": 2,
        "ExpandPointerSwap": False,
        "numSubTiles": 2,
    }
    kernel.update(over)
    # Keep the legacy field realistic; LoopModel Emit must not consult it.
    kernel.setdefault("_HalfPLR", 0 if kernel["UseLoopModel"] else kernel["HalfPLR"])
    return kernel


@pytest.fixture
def seam(monkeypatch):
    """Replace the two seams and hand back the recorded emit list."""
    emitted = []

    def fakeEmit(writer, kernel, tPA, tPB, phase, *, internalPointerSwap=False, kinds=None):
        emitted.append((phase, kinds, internalPointerSwap))
        return f"emit:{phase}"

    monkeypatch.setattr(Emit, "girEmitStage", fakeEmit)
    return emitted


def _program(
    monkeypatch,
    meta=None,
    chain=("steady",),
    *,
    prologue="prologue",
    drains=("drain0", "drain1"),
    peel_depth=2,
):
    from tensilelite.Lowering.gir.nodes import (
        Block,
        BlockRole,
        Program,
        Return,
    )

    prog = Program(entry=prologue)
    prog.add_block(Block(
        prologue,
        term=Return(),
        block_role=BlockRole.prologue(peel_depth),
    ))
    for index, label in enumerate(chain):
        prog.add_block(Block(
            label,
            term=Return(),
            block_role=BlockRole.steady_copy(index, len(chain)),
        ))
    for index, label in enumerate(drains):
        prog.add_block(Block(
            label,
            term=Return(),
            block_role=BlockRole.drain(index),
        ))
    guard = (meta or {}).get("prefetch_guard")
    if guard:
        generation = int(guard["gen"])
        prog.add_block(Block(
            guard["block"],
            term=Return(),
            block_role=BlockRole.prefetch_peel(generation),
        ))
        if guard.get("skip"):
            prog.add_block(Block(
                guard["skip"],
                term=Return(),
                block_role=BlockRole.prefetch_skip(generation),
            ))
        prog.add_block(Block(
            guard["join"],
            term=Return(),
            block_role=BlockRole.join(generation),
        ))
    monkeypatch.setattr(Emit, "loopModelGirProgram", lambda writer, kernel: prog)
    return prog


# --- loopModelSteadyBlocks / loopModelSteadyPhase -------------------------


def test_steady_blocks_is_the_programs_chain(monkeypatch):
    _program(monkeypatch, chain=("a", "b"))
    assert Emit.loopModelSteadyBlocks(_Writer(), _kernel()) == ["a", "b"]


def test_steady_phase_rejects_a_program_without_a_steady_role(monkeypatch):
    _program(monkeypatch, chain=())
    with pytest.raises(RuntimeError, match="no STEADY_COPY block"):
        Emit.loopModelSteadyPhase(_Writer(), _kernel(), 0)


@pytest.mark.parametrize("loopCopy", [0, 1, 7])
def test_steady_phase_serves_one_block_to_every_scaffold_copy(monkeypatch, loopCopy):
    """A single block means the copies differ only in scaffold-owned state."""
    _program(monkeypatch, chain=("only",))
    assert Emit.loopModelSteadyPhase(_Writer(), _kernel(), loopCopy) == "only"


@pytest.mark.parametrize("loopCopy, expected", [(0, "s0"), (1, "s1"), (2, "s2")])
def test_steady_phase_indexes_a_longer_chain_by_copy(monkeypatch, loopCopy, expected):
    _program(monkeypatch, chain=("s0", "s1", "s2"))
    assert Emit.loopModelSteadyPhase(_Writer(), _kernel(), loopCopy) == expected


@pytest.mark.parametrize("loopCopy", [-1, 3])
def test_steady_phase_rejects_a_copy_the_chain_has_no_block_for(monkeypatch, loopCopy):
    _program(monkeypatch, chain=("s0", "s1", "s2"))
    with pytest.raises(RuntimeError, match="has no GIR steady block"):
        Emit.loopModelSteadyPhase(_Writer(), _kernel(), loopCopy)


def test_scaffold_stage_routing_uses_roles_with_opaque_block_ids(monkeypatch, seam):
    _program(
        monkeypatch,
        chain=("node_s",),
        prologue="node_p",
        drains=("node_d0", "node_d1"),
    )
    writer = _Writer(numItersPLR=0)

    Emit.loopModelPrologue(
        writer, _kernel(), None, None, _Module(), {}, {},
        writer.openPrefetchGlobalRead2orMore, writer.closePrefetchGlobalRead2orMore,
        writer.states.numItersPLR)
    Emit.loopModelSteadyIter(
        writer, _kernel(LoopIters=1), None, None, _Module(), _Module(),
        0, "w", "s")
    Emit.loopModelDrainIter(
        writer, _kernel(LoopIters=1, PrefetchGlobalRead=9),
        None, None, _Module(), _Module(), 0, "w", "s", 0)

    assert [phase for phase, _kinds, _swap in seam] == [
        "node_p",
        "node_s",
        "node_d1",
    ]


# --- _prologueGuardLadder -------------------------------------------------


def test_guard_ladder_emits_nothing_without_a_prefetch_guard(monkeypatch, seam):
    _program(monkeypatch, meta={})
    module = _Module()
    writer = _Writer()
    Emit._prologueGuardLadder(
        writer, _kernel(), None, None, module,
        writer.openPrefetchGlobalRead2orMore, writer.closePrefetchGlobalRead2orMore)
    assert seam == [] and module.added == []


def test_guard_ladder_brackets_the_block_and_joins_after_every_close(monkeypatch, seam):
    _program(monkeypatch, meta={"prefetch_guard": {"gen": 1, "block": "g", "join": "j"}})
    writer = _Writer()
    module = _Module()

    Emit._prologueGuardLadder(
        writer, _kernel(PrefetchGlobalRead=9), None, None, module,
        writer.openPrefetchGlobalRead2orMore, writer.closePrefetchGlobalRead2orMore)

    assert [p for p, _k, _s in seam] == ["g", "j"]
    # The PROLOGUE role owns peel depth 2; the legacy kernel PGR value is ignored.
    assert writer.calls == [("open", 1), ("close", 0), ("close", 1), ("close", 2)]
    assert module.added == ["open1", "emit:g", "close0", "close1", "close2", "emit:j"]


def test_guard_ladder_emits_the_skip_block_after_the_single_trip_close(monkeypatch, seam):
    _program(monkeypatch,
             meta={"prefetch_guard": {"gen": 1, "block": "g", "join": "j", "skip": "sk"}})
    module = _Module()

    writer = _Writer()
    Emit._prologueGuardLadder(
        writer, _kernel(PrefetchGlobalRead=2), None, None, module,
        writer.openPrefetchGlobalRead2orMore, writer.closePrefetchGlobalRead2orMore)

    assert [p for p, _k, _s in seam] == ["g", "sk", "j"]
    assert module.added.index("emit:sk") == module.added.index("close1") + 1


# --- loopModelPrologue ----------------------------------------------------


def test_prologue_emits_the_whole_block_and_the_ladder_without_half_plr(monkeypatch, seam):
    _program(monkeypatch, meta={"prefetch_guard": {"gen": 1, "block": "g", "join": "j"}})
    writer = _Writer(numItersPLR=3)
    module, pack, packPre = _Module(), {}, {}

    Emit.loopModelPrologue(
        writer, _kernel(), None, None, module, pack, packPre,
        writer.openPrefetchGlobalRead2orMore, writer.closePrefetchGlobalRead2orMore,
        writer.states.numItersPLR)

    assert [p for p, _k, _s in seam] == ["prologue", "g", "j"]
    assert seam[0][1] == Emit._PROLOGUE_FILL_KINDS, "loopModelFirstLoad issued the loads"
    assert sorted(pack) == [0, 1, 2] and sorted(packPre) == [0, 1, 2]
    assert all(m.count() == 0 for m in pack.values())


def test_prologue_routing_does_not_read_legacy_half_plr_state(monkeypatch, seam):
    _program(monkeypatch, meta={"prefetch_guard": {"gen": 1, "block": "g", "join": "j"}})
    module, pack, packPre = _Module(), {}, {}

    writer = _Writer()
    Emit.loopModelPrologue(
        writer, _kernel(_HalfPLR=1), None, None, module, pack, packPre,
        writer.openPrefetchGlobalRead2orMore, writer.closePrefetchGlobalRead2orMore,
        writer.states.numItersPLR)

    assert [phase for phase, _kinds, _swap in seam] == ["prologue", "g", "j"]
    assert seam[0][1] == Emit._PROLOGUE_FILL_KINDS


@pytest.mark.parametrize("doShadowInit", [0, 1])
def test_first_load_emits_only_the_load_side_of_the_prologue(monkeypatch, seam, doShadowInit):
    """Without a shadow init no label ends the site, so a scheduling fence does."""
    from rocisa.instruction import SSchedulingFence

    _program(monkeypatch, prologue="node_p")
    monkeypatch.setattr(Emit, "Module", lambda _name: _Module())
    writer = _Writer()
    writer.states.doShadowInit = doShadowInit
    first, *rest = Emit.loopModelFirstLoad(writer, _kernel(), None, None).added
    assert first == "emit:node_p"
    assert [type(item) for item in rest] == ([] if doShadowInit else [SSchedulingFence])
    assert seam == [("node_p", Emit._FIRST_LOAD_KINDS, False)]


def test_the_two_prologue_sites_partition_every_planned_kind():
    """A kind in neither set would be dropped, one in both would be emitted twice."""
    import inspect
    import re
    from tensilelite.Lowering.gir import emit_plan
    from tensilelite.Lowering.gir.nodes import FILL_OPS

    planned = set(re.findall(
        r'EmitAction\((?:inst\.op or )?"(\w+)"', inspect.getsource(emit_plan))) | set(FILL_OPS)
    assert "tensor_load" in planned and "ds_load" in planned
    assert not Emit._FIRST_LOAD_KINDS & Emit._PROLOGUE_FILL_KINDS
    assert planned == Emit._FIRST_LOAD_KINDS | Emit._PROLOGUE_FILL_KINDS


def test_prologue_leaves_the_subtile_index_to_kernelwriter(monkeypatch, seam):
    _program(monkeypatch, meta={})
    writer = _Writer()
    writer.states.SubTileIdx = 1
    Emit.loopModelPrologue(
        writer, _kernel(numSubTiles=2), None, None, _Module(), {}, {},
        writer.openPrefetchGlobalRead2orMore, writer.closePrefetchGlobalRead2orMore,
        writer.states.numItersPLR)
    assert writer.states.SubTileIdx == 1


# --- loopModelSteadyIter / loopModelDrainIter -----------------------------


def test_steady_iter_accumulates_the_scaffold_and_emits_at_the_last_substep(monkeypatch, seam):
    _program(monkeypatch, chain=("steady",))
    perLW = _Module()
    perLW.add("lw")
    writer = _Writer(perIterLocalWrite=[(None, _Module()), (None, perLW)])
    module, scaffold = _Module(), _Module()

    # u = 0: scaffold only, nothing emitted yet.
    Emit.loopModelSteadyIter(writer, _kernel(LoopIters=2), None, None, module, scaffold,
                             0, "waitLW0", "sync0", perIterLocalWrite=writer.codes.perIterLocalWrite[0][1])
    assert seam == [] and module.added == []
    assert scaffold.added == ["waitLW0", "sync0"]

    # u = 1: the last substep emits the block, then the accumulated scaffold.
    Emit.loopModelSteadyIter(writer, _kernel(LoopIters=2), None, None, module, scaffold,
                             1, "waitLW1", "sync1", perIterLocalWrite=perLW)
    assert seam == [("steady", None, False)]
    assert scaffold.added == ["waitLW0", "sync0", "waitLW1", "sync1", perLW]
    assert module.added == ["emit:steady", scaffold]


def test_steady_iter_forwards_expand_pointer_swap(monkeypatch, seam):
    _program(monkeypatch, chain=("steady",))
    Emit.loopModelSteadyIter(_Writer(), _kernel(LoopIters=1, ExpandPointerSwap=True),
                             None, None, _Module(), _Module(), 0, "w", "s")
    assert seam == [("steady", None, True)]


def test_steady_iter_skips_an_empty_per_iteration_local_write(monkeypatch, seam):
    _program(monkeypatch, chain=("steady",))
    writer = _Writer(perIterLocalWrite=[(None, _Module())])
    scaffold = _Module()
    Emit.loopModelSteadyIter(
        writer, _kernel(LoopIters=1), None, None, _Module(), scaffold,
        0, "w", "s", perIterLocalWrite=writer.codes.perIterLocalWrite[0][1])
    assert scaffold.added == ["w", "s"]


@pytest.mark.parametrize("remainPgr, expected", [(0, "drain1"), (1, "drain0")])
def test_drain_iter_names_the_block_by_steps_remaining(monkeypatch, seam, remainPgr, expected):
    _program(monkeypatch)
    Emit.loopModelDrainIter(_Writer(), _kernel(LoopIters=1, PrefetchGlobalRead=2),
                            None, None, _Module(), _Module(), 0, "w", "s", remainPgr)
    assert seam == [(expected, None, False)]


def test_drain_iter_holds_the_scaffold_until_the_last_substep(monkeypatch, seam):
    _program(monkeypatch)
    module, scaffold = _Module(), _Module()
    Emit.loopModelDrainIter(_Writer(), _kernel(LoopIters=2), None, None, module, scaffold,
                            0, "w", "s", 0)
    assert seam == [] and module.added == []
    assert scaffold.added == ["w", "s"]


def test_drain_iter_tolerates_an_absent_per_iteration_local_write(monkeypatch, seam):
    _program(monkeypatch)
    writer = _Writer(perIterLocalWrite=[])
    scaffold = _Module()
    Emit.loopModelDrainIter(writer, _kernel(LoopIters=1), None, None, _Module(), scaffold,
                            0, "w", "s", 0)
    assert scaffold.added == ["w", "s"]
