# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GIR frame contract planted for 3-LDS-buffer TDM kernels (GirContract.py).

A recorder stands in for rocisa.GirFrameContract, whose binding only takes records, so the
tests read back exactly what finalizeGirContract handed to StinkyTofu.
"""

import copy
from types import SimpleNamespace

import pytest
import rocisa
from rocisa.code import Label, Module
from rocisa.container import DSModifiers, MemTokenData, sgpr, vgpr
from rocisa.instruction import DSLoadB128, SBranch, SCBranchSCC0, SCBranchSCC1, SMovB32, \
    SSchedulingFence, TensorLoadToLds

from tensilelite.GirContract import GIR_SINGLE_TILE_GUARD, finalizeGirContract, girFrameApplies, \
    girFrameSupports, girNamesStorage, girTagBranch, girTagLdsRead, girTagTensorLoads, \
    girTdmLoadTiles


class _Contract:
    def __init__(self):
        self.generations, self.incomings, self.requires = [], [], []

    def addGeneration(self, gen, ring, entry):
        self.generations.append((gen, ring, entry))

    def addIncoming(self, dst, src, gen, value, relative):
        self.incomings.append((dst, src, gen, value, relative))

    def addRequires(self, dst, src, gen, values):
        self.requires.append((dst, src, gen, values))


@pytest.fixture(autouse=True)
def _recordContract(monkeypatch):
    monkeypatch.setattr(rocisa, "GirFrameContract", _Contract)


def _writer(**states):
    fields = dict(useGirFrame=True, inTailLoop=False, numLDSBlk=3, kernel={"NumWaves": 4})
    fields.update(states)
    return SimpleNamespace(states=SimpleNamespace(**fields), girEdges=[])


def _load(writer, token, tcs=("A",)):
    mod = Module("load")
    mod.add(TensorLoadToLds(sgpr(0, 4), sgpr(4, 8), None, None, comment=""))
    girTagTensorLoads(writer, mod, tcs, [token])
    return mod


def _read(writer, token, tc="A"):
    inst = DSLoadB128(dst=vgpr(0, 4), src=vgpr(10), ds=DSModifiers(offset=0), comment="")
    inst.setMemToken(MemTokenData([token]))
    girTagLdsRead(writer, inst, tc, token)
    return inst


def _branch(writer, cls, target, **edge):
    inst = cls(labelName=target, comment="")
    girTagBranch(writer, inst, target, **edge)
    return inst


def _id(inst):
    return inst.getGirActionData()["action_id"]


def test_loop_back_edge_and_loop_skip_carry_the_ring_phase():
    # The token is the buffer on the path that runs the body once: the back edge arrives one
    # rotation ahead of the loop's reads, the skip one behind the no-load loop's reads.
    w = _writer()
    mod = Module("kernel")
    mod.add(_load(w, 0))
    mod.add(_load(w, 1))
    skip = _branch(w, SCBranchSCC1, "label_LoopEnd")
    mod.add(skip)
    mod.add(Label("LoopBegin", ""))
    loopRead = _read(w, 0)
    mod.add(loopRead)
    mod.add(_load(w, 2))
    back = _branch(w, SCBranchSCC0, "label_LoopBegin")
    mod.add(back)
    mod.add(Label("LoopEnd", ""))
    drainRead = _read(w, 1)
    mod.add(drainRead)

    contract = finalizeGirContract(mod, 3, w.girEdges)

    assert contract.generations == [(0, 3, 0)]
    assert contract.incomings == [
        (_id(drainRead), _id(skip), 0, 2, True),
        (_id(loopRead), _id(back), 0, 1, True),
    ]
    assert contract.requires == []


def test_guard_ties_the_prologue_skip_to_the_single_tile_branch():
    # The prologue skip lands on an empty block (`label_skipPGR2_1`), so finalizeGirContract
    # inserts a scheduling fence there as its own GIR block anchor; the single-tile branch's
    # fall-through anchors on the branch after it.
    w = _writer()
    mod = Module("kernel")
    skipLoad = _branch(w, SCBranchSCC1, "label_skipPGR2_1", sets={GIR_SINGLE_TILE_GUARD: 1})
    mod.add(skipLoad)
    mod.add(_load(w, 1))
    mod.add(SBranch(labelName="label_skipPGR2_2", comment=""))
    skipLabel = Label("skipPGR2_1", "")
    joinLabel = Label("skipPGR2_2", "")
    mod.add(skipLabel)
    mod.add(joinLabel)
    mod.add(SMovB32(sgpr(0), 0, ""))
    mod.add(Label("openLoopL", ""))
    singleTile = _branch(w, SCBranchSCC0, "label_AfterSingleLoopPGRSync",
                         requires={GIR_SINGLE_TILE_GUARD: [0]},
                         fallthroughRequires={GIR_SINGLE_TILE_GUARD: [1]})
    mod.add(singleTile)
    toPGR1 = _branch(w, SBranch, "label_toPGR1")
    mod.add(toPGR1)
    mod.add(Label("AfterSingleLoopPGRSync", ""))
    loopRead = _read(w, 0)
    mod.add(loopRead)
    mod.add(Label("toPGR1", ""))
    drainRead = _read(w, 2)
    mod.add(drainRead)

    contract = finalizeGirContract(mod, 3, w.girEdges)

    flat = mod.flatitems()
    skipIdx = flat.index(skipLabel)
    skipAnchor = flat[skipIdx + 1]
    assert isinstance(skipAnchor, SSchedulingFence)
    assert flat[skipIdx + 2] is joinLabel
    assert contract.generations == [(0, 3, 0), (GIR_SINGLE_TILE_GUARD, 2, 0)]
    assert contract.incomings == [
        (_id(skipAnchor), _id(skipLoad), GIR_SINGLE_TILE_GUARD, 1, False),
        (_id(drainRead), _id(toPGR1), 0, 1, True),
    ]
    assert contract.requires == [
        (_id(loopRead), _id(singleTile), GIR_SINGLE_TILE_GUARD, [0]),
        (_id(toPGR1), _id(singleTile), GIR_SINGLE_TILE_GUARD, [1]),
    ]


def test_empty_fallthrough_requires_block_gets_guard_anchor():
    w = _writer()
    mod = Module("kernel")
    br = _branch(w, SCBranchSCC1, "label_Alt",
                 requires={GIR_SINGLE_TILE_GUARD: [1]},
                 fallthroughRequires={GIR_SINGLE_TILE_GUARD: [0]})
    mod.add(br)
    mod.add(SMovB32(sgpr(0), 0, ""))
    joinLabel = Label("Join", "")
    mod.add(joinLabel)
    read0 = _read(w, 0)
    mod.add(read0)
    mod.add(Label("Alt", ""))
    read1 = _read(w, 1)
    mod.add(read1)

    contract = finalizeGirContract(mod, 3, w.girEdges)

    flat = mod.flatitems()
    joinIdx = flat.index(joinLabel)
    ftAnchor = flat[joinIdx - 1]
    assert isinstance(ftAnchor, SSchedulingFence)
    assert contract.requires == [
        (_id(read1), _id(br), GIR_SINGLE_TILE_GUARD, [1]),
        (_id(ftAnchor), _id(br), GIR_SINGLE_TILE_GUARD, [0]),
    ]


def test_an_edge_leaving_the_contract_region_carries_no_phase():
    # The tail loop and epilogue lie outside the module handed to the contract, so a branch
    # into them names a label with no declared block.
    w = _writer()
    mod = Module("kernel")
    mod.add(_load(w, 0))
    mod.add(_branch(w, SCBranchSCC1, "label_TailLoopBegin"))
    mod.add(_read(w, 0))

    contract = finalizeGirContract(mod, 3, w.girEdges)

    assert contract.incomings == []
    assert contract.requires == []


def test_only_declared_accesses_name_storage():
    w = _writer()
    untagged = DSLoadB128(dst=vgpr(4, 4), src=vgpr(11), ds=DSModifiers(offset=0), comment="")
    assert girNamesStorage(_read(w, 0))
    assert not girNamesStorage(_branch(w, SBranch, "label_X"))
    assert not girNamesStorage(untagged)


def test_tagged_accesses_drop_their_memory_token():
    w = _writer()
    mod = Module("kernel")
    tagged = _read(w, 1)
    untagged = DSLoadB128(dst=vgpr(4, 4), src=vgpr(11), ds=DSModifiers(offset=0), comment="")
    untagged.setMemToken(MemTokenData([1]))
    mod.add(tagged)
    mod.add(untagged)

    finalizeGirContract(mod, 3, w.girEdges)

    assert tagged.getMemToken() is None
    assert list(untagged.getMemToken().tokens) == [1]
    assert untagged.getGirActionData() is None


def test_copied_instructions_get_their_own_action():
    w = _writer()
    original = _read(w, 0)
    mod = Module("kernel")
    mod.add(original)
    mod.add(copy.deepcopy(original))

    finalizeGirContract(mod, 3, w.girEdges)

    ids = [item.getGirActionData()["action_id"] for item in mod.flatitems()]
    assert ids == [1, 2]


def test_wave_shared_load_writes_both_tiles():
    w = _writer()
    mod = _load(w, 2, tcs=("A", "B"))
    accesses = mod.flatitems()[0].getGirActionData()["accesses"]
    assert [(a["operand"], a["is_write"], a["gdelta"], a["ring"]) for a in accesses] == \
        [(0, True, 2, 3), (1, True, 2, 3)]
    assert all(a["cross_agent"] for a in accesses)


def test_only_the_tdm_loads_of_an_issue_module_are_declared():
    # An issue module also carries descriptor setup, which touches no LDS.
    w = _writer()
    mod = Module("issue")
    setup = SMovB32(sgpr(0), 0, "")
    load = TensorLoadToLds(sgpr(0, 4), sgpr(4, 8), None, None, comment="")
    mod.add(setup)
    mod.add(load)
    girTagTensorLoads(w, mod, ("A",), [0])
    assert setup.getGirActionData() is None
    assert [a["operand"] for a in load.getGirActionData()["accesses"]] == [0]


def test_mx_scale_reads_are_declared_on_their_own_operands():
    w = _writer()
    operands = [_read(w, 1, tc).getGirActionData()["accesses"][0]["operand"]
                for tc in ("A", "B", "MXSA", "MXSB")]
    assert operands == [0, 1, 2, 3]


def _tdmKernel(numWaves=4, fuse=0, mxA=32, mxB=32, **extra):
    kernel = {"enableTDMA": True, "enableTDMB": True, "TDMInst": 3, "NumWaves": numWaves,
              "TDMFuse": fuse, "ProblemType": {"MXBlockA": mxA, "MXBlockB": mxB}}
    kernel.update(extra)
    return kernel


@pytest.mark.parametrize("kernel, expected", [
    # TDMFuse=0: {A,B} and {MXSA,MXSB}, each set split by wave parity.
    (_tdmKernel(), {"A": ("A", "B"), "B": ("A", "B"), "MXSA": ("MXSA", "MXSB")}),
    # TDMFuse=1: each scale rides its data tensor's set.
    (_tdmKernel(fuse=1), {"A": ("A", "MXSA"), "B": ("MXSB", "B")}),
    # TDMFuse=2 on 4 waves: A, MXSA and MXSB share one set; B has its own.
    (_tdmKernel(fuse=2), {"A": ("A", "MXSA", "MXSB"), "B": ("B",)}),
    # TDMFuse=2 on 2 waves: MXSB shares MXSA's wave and issues after the set's load.
    (_tdmKernel(numWaves=2, fuse=2), {"A": ("A", "MXSA"), "MXSB": ("MXSB",)}),
    # Only MXSA present: the scale set carries it alone.
    (_tdmKernel(mxB=0), {"A": ("A", "B"), "MXSA": ("MXSA",)}),
    (_tdmKernel(mxA=0, mxB=0), {"A": ("A", "B")}),
    # One wave or the subtile path: a load per tensor.
    (_tdmKernel(numWaves=1), {"A": ("A",), "MXSA": ("MXSA",), "MXSB": ("MXSB",)}),
    (_tdmKernel(UseSubtileImpl=True), {"A": ("A",), "MXSA": ("MXSA",)}),
    # A tensor no descriptor set carries keeps a load of its own.
    (_tdmKernel(), {"Metadata": ("Metadata",)}),
])
def test_a_tdm_load_writes_every_tile_its_descriptor_set_moves(kernel, expected):
    assert {tc: girTdmLoadTiles(kernel, tc) for tc in expected} == expected


@pytest.mark.parametrize("states", [{"useGirFrame": False}, {"inTailLoop": True}])
def test_nothing_is_declared_outside_the_contract(states):
    w = _writer(**states)
    mod = Module("kernel")
    mod.add(_load(w, 0))
    mod.add(_read(w, 0))
    mod.add(_branch(w, SBranch, "label_X"))

    assert finalizeGirContract(mod, 3, w.girEdges) is None


def _supported(**overrides):
    state = {
        "ISA": (12, 5, 0), "_ScheduleIterAlg": 0, "_StinkyTofuOptLevel": 3,
        "PrefetchGlobalRead": 2, "enableTDMA": True, "enableTDMB": True,
        "NumThreads": 128, "WavefrontSize": 32, "LocalSplitU": 1, "TDMSplit": False,
        "PrefetchAcrossPersistent": False, "1LDSBuffer": 0, "HalfPLR": False,
        "ExpandPointerSwap": False, "UnrollLoopSwapGlobalReadOrder": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0},
    }
    problemType = overrides.pop("ProblemType", {})
    state.update(overrides)
    state["ProblemType"].update(problemType)
    return state


def test_three_buffers_are_kept_where_the_contract_applies():
    assert girFrameSupports(_supported(), decoupled=False)
    assert girFrameSupports(_supported(LocalSplitU=2), decoupled=False)
    assert girFrameSupports(_supported(**{"1LDSBuffer": -1}), decoupled=False)
    assert girFrameSupports(_supported(ProblemType={"MXBlockA": 32, "MXBlockB": 32}),
                            decoupled=False)


@pytest.mark.parametrize("overrides", [
    {"ISA": (9, 5, 0)},
    {"_ScheduleIterAlg": 3},
    {"_StinkyTofuOptLevel": 0},
    {"PrefetchGlobalRead": 1},
    {"enableTDMB": False},
    {"NumThreads": 32},
    {"WaveSplitK": True},
    {"TDMSplit": True},
    {"PrefetchAcrossPersistent": True},
    {"1LDSBuffer": 1},
    {"HalfPLR": True},
    {"ExpandPointerSwap": True},
    {"UnrollLoopSwapGlobalReadOrder": 1},
    {"DirectToVgprA": True},
    {"ProblemType": {"Sparse": 1}},
])
def test_other_kernels_fall_back_to_two_buffers(overrides):
    assert not girFrameSupports(_supported(**overrides), decoupled=False)


def test_decoupled_prefetch_falls_back_to_two_buffers():
    assert not girFrameSupports(_supported(), decoupled=True)


def test_the_contract_applies_to_supported_kernels_on_three_buffers():
    kernel = _supported(TDMPlusLdsBuf=1)
    assert girFrameApplies(kernel, numLdsBlk=3, dcpTokenGate=False)
    assert not girFrameApplies(dict(kernel, TDMPlusLdsBuf=0), numLdsBlk=3, dcpTokenGate=False)
    assert not girFrameApplies(kernel, numLdsBlk=2, dcpTokenGate=False)
    assert not girFrameApplies(dict(kernel, HalfPLR=True), numLdsBlk=3, dcpTokenGate=False)


def test_loop_model_kernels_keep_their_own_contract():
    kernel = _supported(TDMPlusLdsBuf=1, UseLoopModel=True)
    assert not girFrameApplies(kernel, numLdsBlk=3, dcpTokenGate=False)
