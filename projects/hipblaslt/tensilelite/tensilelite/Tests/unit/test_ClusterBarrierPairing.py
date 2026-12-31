# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regression tests for cluster-barrier signal/wait pairing.

The cluster-scope barrier handshake is split into a ``signal`` half and a
``wait`` half so the cross-CU latency can hide behind intervening WMMAs. The
wait must nonetheless dominate every early-exit branch (``SkipToNLL``,
``SkipToNGLL``, ``SkipTailLoopL`` etc.) that follows the signal; otherwise a
taken branch leaves the barrier signalled but never waited, desyncing the
cluster handshake (FFM assertion / incorrect on hardware).

These tests exercise ``insertClusterBarrier`` directly with a mock writer so
they stay fast and hardware-free.
"""

from unittest.mock import MagicMock

import pytest

from rocisa.code import Label, Module
from rocisa.container import ContinuousRegister, DSModifiers, sgpr, vgpr
from rocisa.instruction import DSLoadB64, DSStoreB32, GirActionKind, Instruction, SAndB32, SBarrier, SBfeU32, SBranch, SBitcmp1B32, SCBranchSCC1, SCLongBranchScc1, SCmpEQU32, SCmpLeU32, SLongBranchNegative, SLongBranchPositive, SLShiftRightB32, SMovB32, SNop, TensorLoadToLds, VReadfirstlaneB32

from tensilelite.Components.DecouplePGR import dcpThickGateFromTokenPasses
from tensilelite.Components.GirFrame import Recorder
from tensilelite.Components.Subtile.ClusterBarrier import insertClusterBarrier
from tensilelite.KernelWriter import SCAFFOLD_OWNED_SYNC, KernelWriter, stripGirFencedBarriers
from toolchain_test_helpers import use_isa


pytestmark = pytest.mark.unit


def _mockWriter():
    writer = MagicMock()
    # ClusterBarrier requires the HasClusterBarrier asm capability.
    writer.states.asmCaps.get.return_value = True
    writer.labels.getUniqueNamePrefix.side_effect = lambda prefix: prefix + "_TEST"
    return writer


def _kernel():
    return {"ClusterBarrier": True}


def _isSignal(inst):
    return isinstance(inst, SBarrier) and "cluster_barrier signal" in str(inst)


def _isClusterWait(inst):
    return (isinstance(inst, SBarrier)
            and "cluster_barrier wait" in str(inst)
            and "workgroup" not in str(inst))


def _indices(items):
    sig = next(i for i, x in enumerate(items) if _isSignal(x))
    wait = next(i for i, x in enumerate(items) if _isClusterWait(x))
    return sig, wait


def test_wait_dominates_early_exit_branch():
    """The cluster wait must sit after the signal but before the first exit."""
    module = Module("section")
    module.add(SCmpEQU32(sgpr("LoopCounterL"), 1, "LoopCounter LE 1?"))
    module.add(SCBranchSCC1("label_SkipToNLL", "skip to NLL"))
    module.add(SCmpEQU32(sgpr("LoopCounterL"), 2, "LoopCounter LE 2?"))
    module.add(SCBranchSCC1("label_SkipToNGLL", "skip to NGLL"))

    items = insertClusterBarrier(module, _mockWriter(), _kernel()).flatitems()
    sig, wait = _indices(items)
    firstExit = next(i for i, x in enumerate(items) if isinstance(x, SCBranchSCC1))

    assert sig < wait < firstExit, (
        "cluster wait must follow the signal and precede the first early-exit "
        "branch so no taken branch can skip it"
    )


def test_wait_never_placed_after_exit_branch():
    """Anti-regression: no early-exit branch may precede the cluster wait."""
    module = Module("section")
    module.add(SCmpEQU32(sgpr("LoopCounterL"), 32, "LoopCounter LE 32?"))
    module.add(SCBranchSCC1("label_SkipTailLoopL", "early-exit tail"))

    items = insertClusterBarrier(module, _mockWriter(), _kernel()).flatitems()
    _, wait = _indices(items)

    exitsBeforeWait = [i for i, x in enumerate(items)
                       if isinstance(x, SCBranchSCC1) and i < wait]
    assert not exitsBeforeWait, (
        "an early-exit branch precedes the cluster wait; the barrier can be "
        "signalled but never waited on that path"
    )


# Wave-divergent barrier hazard: no barrier only under a wave-parity guard.


LDS_TOKEN = 0

#: The actions of the instructions `_noted` marks, which every writer here reads.
_ACTIONS = Recorder.ActionLog()


class _Writer:
    """Pass reads fallback SIA, kernel name, and per-instance overflowedResources."""

    class _States:
        def __init__(self):
            self.scheduleIterAlg = 0
            self.kernelName = "unit_test_kernel"
            self.overflowedResources = 0
            # No fixture builds the three-buffer TDM path, so LdsCursor.backEdgeMap is {}.
            self.kernel = {}
            # The two-buffer tables LdsStorageMap.install writes; the storage check looks each
            # barrier token up in them.
            from tensilelite.Components.GirFrame.Recorder import LdsTokenState
            self.ldsTokens = LdsTokenState(
                buffer0=0, buffer1=1, bufferMeta=4, split=[[0, 2], [1, 6]], epilogue=0, dcpTokenGate=False)
            self.numLDSBlk = 2

    class _DebugConfig:
        printSolutionRejectionReason = False

    def __init__(self):
        self.states = _Writer._States()
        self.girActions = _ACTIONS
        self.debugConfig = _Writer._DebugConfig()

    def setOverflowedResources(self, kernel, code):
        """Record the code only; test_overflowed_resources_fail_fast tests stopping on it."""
        self.states.overflowedResources = code


def _waveParityKernel(**overrides):
    # OptLevel 3 + derived SIA 0 + TDM on both tensors + more than one wave.
    kernel = {
        "NumThreads": 128,
        "WavefrontSize": 32,
        "_StinkyTofuOptLevel": 3,
        "_ScheduleIterAlg": 0,
        "enableTDMA": True,
        "enableTDMB": True,
        "PrefetchGlobalRead": 2,
    }
    kernel.update(overrides)
    return kernel


# Divergent pair with separate TDM descriptors => DCP_THICK_GATE_TOKENS.
_TOKEN_GATE_KEYS = {
    "PrefetchGlobalReadA": 2,
    "PrefetchGlobalReadB": 1,
    "TDMFuse": 1,
    "TDMInst": 3,
    "TDMSplit": False,
    "UseSubtileImpl": False,
    "NumWaves": 4,
    "ProblemType": {"MXBlockA": 32, "MXBlockB": 32},
}


def _runPass(kernel, root):
    writer = _Writer()
    KernelWriter.postMainLoopBarrierCheckAndReset(writer, kernel, root)
    return writer


# overflowedResources code: no workgroup-wide position for a rebuilt LDS barrier.
_REJECTED = 10


def _noted(inst):
    """`inst` as the recorder leaves an access of buffer LDS_TOKEN."""
    action = _ACTIONS.add(Recorder.ActionRecord(Recorder.NOTE, buffers=(LDS_TOKEN,)))
    return Recorder._attachTokens(inst, [LDS_TOKEN], Recorder.Stamp(action, "Other"))


def _read():
    inst = DSLoadB64(dst=vgpr("ValuA_X0_I0", 2), src=vgpr("LocalReadAddrA"),
                     ds=DSModifiers(offset=0), comment="read the block")
    return _noted(inst)


def _fill():
    inst = TensorLoadToLds(sgpr("tdmAGroup0", 4), sgpr("tdmAGroup1", 8), None, None,
                          "refill the block")
    return _noted(inst)


def _guardedFillTree(guardOpener):
    """Writer shape: the guard in one module, the conflicting fill in another."""
    root = Module("kernelBody")
    root.add(_read())

    end = Label("DcpEarlyFillAEnd", "")
    guarded = Module("TDM decoupled early fill B")
    guarded.add(guardOpener())
    guarded.add(SCBranchSCC1(labelName=end.getLabelName(),
                             comment="B is single-buffered, its fill moves late"))
    # Separate module: the fill is not in the same module as the branch.
    fillGroup = Module("globalReadA")
    fillGroup.add(_fill())
    guarded.add(fillGroup)
    guarded.add(end)
    root.add(guarded)
    return root, guarded, fillGroup


def _waveParityCompare():
    return SBitcmp1B32(src0=sgpr("WaveIdx"), src1=0, comment="check wave parity")


def _tripCountCompare():
    return SCmpLeU32(src0=sgpr("LoopCounterL"), src1=1, comment="LoopCounterL < EndCounter")


# Allocator temp for the recomputed index: a number, not a symbol.
_WAVE_TEMP = 5


def _recomputedWaveParityCompare():
    """Same guard where sgprWaveIdx is no longer live; the compare is a number, not a symbol."""
    module = Module("recomputed wave index")
    module.add(VReadfirstlaneB32(dst=sgpr(_WAVE_TEMP), src=vgpr("Serial"),
                                 comment="get tId"))
    module.add(SLShiftRightB32(dst=sgpr(_WAVE_TEMP), shiftHex=5,
                               src=sgpr(_WAVE_TEMP), comment="waveId"))
    module.add(SBitcmp1B32(src0=sgpr(_WAVE_TEMP), src1=0, comment="check wave parity"))
    return module


def _reusedTemporaryCompare():
    """The temporary is reused for something else; the branch is workgroup-uniform."""
    module = Module("reused temporary")
    module.add(VReadfirstlaneB32(dst=sgpr(_WAVE_TEMP), src=vgpr("Serial"),
                                 comment="get tId"))
    module.add(SLShiftRightB32(dst=sgpr(_WAVE_TEMP), shiftHex=5,
                               src=sgpr(_WAVE_TEMP), comment="waveId"))
    module.add(SAndB32(dst=sgpr(_WAVE_TEMP), src0=sgpr("GSU"), src1=0x3fff,
                       comment="the number is reused for something else"))
    module.add(SCmpEQU32(src0=sgpr(_WAVE_TEMP), src1=1, comment="GSU == 1"))
    return module


def _packedArgTypeWaveParityCompare():
    """Same guard where sgprWaveIdx has been released; parity rides ArgType bit 8."""
    return SBitcmp1B32(src0=sgpr("ArgType"), src1=8, comment="check wave parity")


def _maskedArgTypeDomainCompare():
    """cmpNamedArgTypeEq shape: the named domain is the low byte, masked into a temp."""
    module = Module("masked ArgType domain")
    module.add(SAndB32(dst=sgpr(_WAVE_TEMP), src0=sgpr("ArgType"), src1=hex(0xFF),
                       comment="mask ArgType domain (bits 8+ = TDM wave id)"))
    module.add(SCmpEQU32(src0=sgpr(_WAVE_TEMP), src1=2, comment="ArgType == 2 ?"))
    return module


def _flatten(module):
    out = []
    for item in module.items():
        if isinstance(item, Module):
            out.extend(_flatten(item))
        else:
            out.append(item)
    return out


def _isLabelDef(leaf):
    return not isinstance(leaf, Instruction) and hasattr(leaf, "getLabelName")


def _waveParityGuardedBarriers(module):
    """Barriers reachable only when a wave-parity branch falls through."""
    leaves = _flatten(module)
    labelIndex = {}
    for i, leaf in enumerate(leaves):
        if _isLabelDef(leaf):
            labelIndex.setdefault(leaf.getLabelName(), i)

    offending = []
    openEnds = []
    sccIsWaveParity = False
    for i, leaf in enumerate(leaves):
        openEnds = [e for e in openEnds if e > i]
        if isinstance(leaf, SBarrier):
            if openEnds:
                offending.append((i, str(leaf).strip()))
            continue
        if isinstance(leaf, (SBitcmp1B32, SCmpLeU32)):
            text = str(leaf)
            sccIsWaveParity = "sgprWaveIdx" in text or "sgprArgType" in text
            continue
        target = getattr(leaf, "labelName", None)
        if target is not None and sccIsWaveParity:
            end = labelIndex.get(target)
            if end is not None and end > i:
                openEnds.append(end)
    return offending


def _barriers(module):
    return [leaf for leaf in _flatten(module) if isinstance(leaf, SBarrier)]


def test_no_barrier_is_reachable_only_under_a_wave_parity_guard():
    root, _guarded, _fillGroup = _guardedFillTree(_waveParityCompare)
    _runPass(_waveParityKernel(), root)

    offending = _waveParityGuardedBarriers(root)
    assert not offending, (
        "%d barrier(s) sit between a wave-parity s_cbranch and its target, so only "
        "the waves that fall through execute them: %s" % (len(offending), offending))


def test_the_guarded_fill_is_still_synchronised():
    """Must not be met by emitting nothing."""
    root, guarded, fillGroup = _guardedFillTree(_waveParityCompare)
    _runPass(_waveParityKernel(), root)

    assert len(_barriers(root)) == 1, \
        "expected exactly one barrier for the one write-after-read, got %d" % len(_barriers(root))
    assert not [x for x in fillGroup.items() if isinstance(x, SBarrier)], \
        "the barrier is still inside the guarded fill group"
    items = guarded.items()
    barrierAt = next(i for i, x in enumerate(items) if isinstance(x, SBarrier))
    branchAt = next(i for i, x in enumerate(items) if isinstance(x, SCBranchSCC1))
    assert barrierAt < branchAt, \
        "the barrier must precede the branch that only some waves fall through"


def test_a_workgroup_uniform_branch_does_not_move_the_barrier():
    """A trip-count branch is workgroup-uniform; hoisting would leave the loop."""
    root, guarded, fillGroup = _guardedFillTree(_tripCountCompare)
    _runPass(_waveParityKernel(), root)

    assert len(_barriers(root)) == 1
    assert [x for x in fillGroup.items() if isinstance(x, SBarrier)], \
        "the barrier moved out of a branch that the whole workgroup takes together"


def test_the_pass_does_not_run_below_optlevel_3():
    root, _guarded, fillGroup = _guardedFillTree(_waveParityCompare)
    authored = SBarrier(comment="author barrier")
    fillGroup.add(authored)

    _runPass(_waveParityKernel(_StinkyTofuOptLevel=0), root)

    assert [x for x in fillGroup.items() if x is authored], \
        "the pass ran at OptLevel 0 and removed a barrier the writer placed"
    assert len(_barriers(root)) == 1


def test_the_pass_preserves_the_single_loop_pgr_edge_barrier():
    """The taken bypass edge owns synchronization that the linear walk cannot rebuild; the writer
    marks it as a scaffold-owned sync."""
    toPGR1 = Label("toPGR1", "")
    edgeBarrier = SBarrier(comment="single-loop PGR bypass sync")
    edgeSync = Module(SCAFFOLD_OWNED_SYNC)
    edgeSync.add(edgeBarrier)
    authored = SBarrier(comment="ordinary writer barrier")
    root = Module("kernelBody")
    loop = Module("main loop")
    loop.add(_fill())
    loop.add(edgeSync)
    loop.add(_branchTo(toPGR1, "single-loop bypass"))
    loop.add(_fill())
    loop.add(authored)
    loop.add(_read())
    loop.add(toPGR1)
    loop.add(_read())
    root.add(loop)

    _runPass(_waveParityKernel(), root)

    barriers = _barriers(root)
    assert edgeBarrier in barriers, "the planner removed the path-local bypass barrier"
    assert authored not in barriers, "an ordinary authored barrier was not rebuilt"
    assert len(barriers) > 1, "the preserved edge barrier disabled normal planning"


def test_the_pass_preserves_the_sdma_handshake_barrier():
    handshake = SBarrier(comment="fused-A2A SDMA handshake sync: all waves done before counter election")
    authored = SBarrier(comment="ordinary writer barrier")
    root = _seq(_fill(), authored, _read(), handshake)

    _runPass(_waveParityKernel(), root)

    barriers = _barriers(root)
    assert handshake in barriers, "the planner removed the SDMA handshake barrier"
    assert authored not in barriers, "an ordinary authored barrier was not rebuilt"


def _girAction(action):
    inst = SNop(0, "GIR action %d" % action)
    inst.setGirActionData(action, action, GirActionKind.Other, [])
    return inst


_SWAPS = {action: Recorder.ActionRecord(Recorder.SWAP) for action in (0, 1)}
_SWAPS[2] = Recorder.ActionRecord(Recorder.NOTE, buffers=(LDS_TOKEN,))


def test_a_legacy_kernel_gir_owns_strips_only_the_barriers_between_gir_s_first_and_last_action():
    """GIR's frame contract describes a legacy kernel's LDS accesses only from GIR's first action
    on, so a barrier before that action stays, as do one after the last action, a cluster-scope
    barrier, the local barrier of a cluster handshake and a scaffold-owned sync. An instruction that only notes its buffers is no action."""
    use_isa("gfx1250", 32)
    tileStart, inLoop, escape, tail = (SBarrier(comment=comment) for comment in
                                       ("tile start", "loop", "escape", "tail loop"))
    cluster = SBarrier(True, True, True, "cluster wait")
    handshake = _seq(SBarrier(comment="handshake"), SBarrier(True, False, True, "cluster signal"))
    owned = Module(SCAFFOLD_OWNED_SYNC)
    owned.add(escape)
    root = Module("kernelBody")
    root.add(_girAction(2))
    root.add(tileStart)
    root.add(_seq(_girAction(0), inLoop, owned, _seq(cluster), handshake, _girAction(1)))
    root.add(tail)
    root.add(_girAction(2))

    assert cluster.clusterScope and not inLoop.clusterScope
    assert stripGirFencedBarriers(root, _SWAPS) == 1
    assert [barrier.comment for barrier in _barriers(root)] \
        == ["tile start", "escape", "cluster wait", "handshake", "cluster signal", "tail loop"]


def test_the_pass_preserves_pgr1_tdm_synchronization():
    """PGR1's authored tensor drain and extra barrier are one synchronization unit."""
    firstBarrier = SBarrier(comment="PGR, and wait until LW done to sync")
    secondBarrier = SBarrier(comment="PGR1 and TDM, another wait to sync")
    root = _seq(_fill(), firstBarrier, secondBarrier, _read())

    _runPass(_waveParityKernel(PrefetchGlobalRead=1), root)

    assert _barriers(root) == [firstBarrier, secondBarrier], \
        "the planner replaced PGR1's required authored TDM barrier pair"


def test_the_pass_runs_at_optlevel_0_for_a_decoupled_token_gate():
    """A TOKENS thick gate rebuilds barriers at any opt level."""
    kernel = _waveParityKernel(_StinkyTofuOptLevel=0, **_TOKEN_GATE_KEYS)
    assert dcpThickGateFromTokenPasses(kernel), \
        "expected token-based thick gate"

    root, guarded, fillGroup = _guardedFillTree(_waveParityCompare)
    authored = SBarrier(comment="author barrier")
    fillGroup.add(authored)

    _runPass(kernel, root)

    assert not [x for x in fillGroup.items() if x is authored], \
        "the writer's barrier survived, so the token-driven rebuild did not run"
    assert len(_barriers(root)) == 1
    items = guarded.items()
    barrierAt = next(i for i, x in enumerate(items) if isinstance(x, SBarrier))
    branchAt = next(i for i, x in enumerate(items) if isinstance(x, SCBranchSCC1))
    assert barrierAt < branchAt, \
        "the rebuilt barrier must precede the branch only some waves fall through"


def test_a_wave_index_recomputed_into_a_temporary_still_guards():
    """By-number half of the detector; tenure must survive in-place refine."""
    root, _guarded, fillGroup = _guardedFillTree(_recomputedWaveParityCompare)
    _runPass(_waveParityKernel(), root)

    assert len(_barriers(root)) == 1, \
        "expected exactly one barrier for the one write-after-read, got %d" % len(_barriers(root))
    assert not [x for x in fillGroup.items() if isinstance(x, SBarrier)], \
        "the barrier is still inside a fill guarded by a wave index held in a temporary"
    leaves = _flatten(root)
    barrierAt = next(i for i, x in enumerate(leaves) if isinstance(x, SBarrier))
    branchAt = next(i for i, x in enumerate(leaves) if isinstance(x, SCBranchSCC1))
    assert barrierAt < branchAt, \
        "the barrier must precede the branch that only some waves fall through"


def test_a_temporary_reused_after_the_wave_index_is_not_a_wave_index():
    """A register that once held a wave index is not one forever."""
    root, _guarded, fillGroup = _guardedFillTree(_reusedTemporaryCompare)
    _runPass(_waveParityKernel(), root)

    assert len(_barriers(root)) == 1
    assert [x for x in fillGroup.items() if isinstance(x, SBarrier)], \
        "a barrier was hoisted out of a branch the whole workgroup takes, because " \
        "the register it compares had held a wave index earlier"


def test_a_wave_parity_packed_into_argtype_still_guards():
    """Packed half of the detector; WaveIdx is released before the guard runs."""
    root, _guarded, fillGroup = _guardedFillTree(_packedArgTypeWaveParityCompare)
    _runPass(_waveParityKernel(), root)

    assert not _waveParityGuardedBarriers(root), \
        "a barrier sits between a packed-parity s_cbranch and its target, so only the " \
        "waves that fall through execute it"
    assert len(_barriers(root)) == 1, \
        "expected exactly one barrier for the one write-after-read, got %d" % len(_barriers(root))
    assert not [x for x in fillGroup.items() if isinstance(x, SBarrier)], \
        "the barrier is still inside a fill guarded by the parity packed in ArgType bit 8"
    leaves = _flatten(root)
    barrierAt = next(i for i, x in enumerate(leaves) if isinstance(x, SBarrier))
    branchAt = next(i for i, x in enumerate(leaves) if isinstance(x, SCBranchSCC1))
    assert barrierAt < branchAt, \
        "the barrier must precede the branch that only some waves fall through"


def test_a_masked_argtype_domain_test_is_not_a_wave_index():
    """The named domain is the low byte, which the whole workgroup reads the same."""
    root, _guarded, fillGroup = _guardedFillTree(_maskedArgTypeDomainCompare)
    _runPass(_waveParityKernel(), root)

    assert len(_barriers(root)) == 1
    assert [x for x in fillGroup.items() if isinstance(x, SBarrier)], \
        "a barrier was hoisted out of a branch the whole workgroup takes, because the " \
        "domain test it compares names ArgType in its comment"


def _packed(*insts):
    module = Module("wave index taken out of ArgType")
    for inst in insts:
        module.add(inst)
    return module


@pytest.mark.parametrize("compare, divergent", [
    (lambda: SBitcmp1B32(src0=sgpr("ArgType"), src1=9, comment=""), True),
    # The host's pure-gemm bit, which the whole workgroup reads the same.
    (lambda: SBitcmp1B32(src0=sgpr("ArgType"), src1=29, comment=""), False),
    (lambda: _packed(SLShiftRightB32(dst=sgpr(_WAVE_TEMP), shiftHex=8, src=sgpr("ArgType"), comment=""),
                     SAndB32(dst=sgpr(_WAVE_TEMP), src0=sgpr(_WAVE_TEMP), src1=hex(3), comment=""),
                     SCmpEQU32(src0=sgpr(_WAVE_TEMP), src1=1, comment="")), True),
    (lambda: _packed(SBfeU32(dst=sgpr(_WAVE_TEMP), src0=sgpr("ArgType"), src1="0x20008", comment=""),
                     SCmpEQU32(src0=sgpr(_WAVE_TEMP), src1=1, comment="")), True),
    (lambda: _packed(SMovB32(dst=sgpr(_WAVE_TEMP), src=sgpr("WaveIdx"), comment=""),
                     SCmpEQU32(src0=sgpr(_WAVE_TEMP), src1=1, comment="")), True),
    (lambda: _packed(SMovB32(dst=sgpr(_WAVE_TEMP), src=sgpr("WaveIdx"), comment=""),
                     SMovB32(dst=sgpr(_WAVE_TEMP), src=sgpr("LoopCounterK"), comment=""),
                     SCmpEQU32(src0=sgpr(_WAVE_TEMP), src1=1, comment="")), False),
    # An s_and leaves whether its result is nonzero in SCC.
    (lambda: SAndB32(dst=sgpr(_WAVE_TEMP), src0=sgpr("WaveIdx"), src1=1, comment=""), True),
], ids=["wave_bit", "pure_gemm_bit", "shifted_and_masked", "bit_field", "copied", "reused",
        "scc_of_an_and"])
def test_a_barrier_leaves_a_branch_exactly_when_it_tests_the_wave_index(compare, divergent):
    root, _guarded, fillGroup = _guardedFillTree(compare)
    _runPass(_waveParityKernel(), root)
    assert len(_barriers(root)) == 1
    inside = [x for x in fillGroup.items() if isinstance(x, SBarrier)]
    assert bool(inside) is not divergent


def _seq(*leaves):
    """One module holding the given leaves, so flattened order is written order."""
    root = Module("kernelBody")
    for leaf in leaves:
        root.add(leaf)
    return root


def _branchTo(label, comment):
    return SCBranchSCC1(labelName=label.getLabelName(), comment=comment)


def test_a_token_already_touched_in_the_divergent_region_is_rejected():
    """Read then refill inside one divergent region needs a workgroup-wide barrier."""
    guardEnd = Label("BarrierRejectGuardEnd", "")
    root = _seq(
        _fill(),                                        # block written outside
        _waveParityCompare(),
        _branchTo(guardEnd, "only one parity falls through"),
        _read(),                                        # hoists cleanly
        _fill(),                                        # token already touched inside
        guardEnd,
    )

    writer = _runPass(_waveParityKernel(), root)

    assert writer.states.overflowedResources == _REJECTED, (
        "the pass accepted a kernel whose barrier can only be placed where some "
        "waves branch over it")
    assert not _barriers(root), "declined, but a barrier was still inserted"


def test_a_guard_that_opens_outside_the_loop_is_rejected():
    """Hoisting outside the loop turns a per-iteration barrier into a per-kernel one."""
    guardEnd = Label("BarrierRejectGuardEnd", "")
    loopBegin = Label("LoopBeginL", "")
    root = _seq(
        _fill(),
        _waveParityCompare(),
        _branchTo(guardEnd, "region opens before the loop"),
        loopBegin,                                      # loop boundary
        _read(),                                        # transition inside the loop
        _branchTo(loopBegin, "back-edge"),
        guardEnd,
    )

    # PrefetchGlobalRead=2 leaves the back-edge token model empty, isolating the
    # loop boundary from loop-head token state.
    writer = _runPass(_waveParityKernel(PrefetchGlobalRead=2), root)

    assert writer.states.overflowedResources == _REJECTED, (
        "a barrier was accepted whose only placement moves it out of the loop it "
        "has to run in")
    assert not _barriers(root)


def test_a_loop_prologue_barrier_inside_a_divergent_region_is_rejected():
    """A loop-prologue barrier is pinned to the loop label."""
    guardEnd = Label("BarrierRejectGuardEnd", "")
    loopBegin = Label("LoopBeginL", "")
    root = _seq(
        _fill(),
        _waveParityCompare(),
        _branchTo(guardEnd, "region opens before the loop label"),
        loopBegin,                                      # prologue barrier belongs here
        _read(),
        _branchTo(loopBegin, "back-edge"),
        guardEnd,
    )

    # PrefetchGlobalRead<2 turns on the back-edge model that produces a
    # loop-prologue barrier. Use 0 because PGR1 TDM keeps authored barriers.
    writer = _runPass(_waveParityKernel(PrefetchGlobalRead=0), root)

    assert writer.states.overflowedResources == _REJECTED
    assert not _barriers(root)


def test_the_successful_hoist_is_still_accepted():
    root, _guarded, _fillGroup = _guardedFillTree(_waveParityCompare)

    writer = _runPass(_waveParityKernel(), root)

    assert writer.states.overflowedResources == 0, \
        "expected overflowedResources=0"
    assert len(_barriers(root)) == 1


def _store():
    inst = DSStoreB32(dstAddr=vgpr("Addr"), src=vgpr("Data"),
                      ds=DSModifiers(offset=0), comment="store bias")
    return _noted(inst)


_LONG_BRANCH_TEMP = ContinuousRegister(10, 3)


def _longBranchTo(label, comment):
    """What the writer emits when the target may be out of a short branch's reach."""
    return SCLongBranchScc1(label, _LONG_BRANCH_TEMP, "NoBranch_" + label.getLabelName(),
                            "Positive_" + label.getLabelName(), 1, comment)


def _jumpTo(label):
    return SBranch(labelName=label.getLabelName(), comment="done")


def _longJumpTo(label):
    return SLongBranchPositive(label, _LONG_BRANCH_TEMP, "done")


@pytest.mark.parametrize("jumpTo", [_jumpTo, _longJumpTo], ids=["jump", "long-jump"])
@pytest.mark.parametrize("branchTo", [_branchTo, _longBranchTo], ids=["branch", "long-branch"])
def test_each_mutually_exclusive_branch_arm_gets_its_own_barrier(branchTo, jumpTo):
    """Arms of an if/else are exclusive, so one arm's write must not hide the next arm's hazard.

    Shape of the epilogue bias load: the LDS block is read by the main loop, then one of
    several arms (FactorDim / BiasType) overwrites it. Each arm needs a barrier before its
    own store; a linear walk only emitted one in the first arm.
    """
    armB = Label("Load_Biasf16_0", "")
    armC = Label("Load_Biasf32_1", "")
    end = Label("Load_Bias_End", "")
    root = _seq(
        _read(),
        _tripCountCompare(),
        branchTo(armB, "BiasType != f32"),
        _store(),                                       # arm A (fall-through)
        jumpTo(end),
        armB,
        _tripCountCompare(),
        branchTo(armC, "FactorDim != 0"),
        _store(),                                       # arm B, reached only via the branch
        jumpTo(end),
        armC,
        _store(),                                       # arm C
        jumpTo(end),
        end,
    )

    writer = _runPass(_waveParityKernel(), root)

    assert writer.states.overflowedResources == 0
    leaves = _flatten(root)
    for arm in (armB, armC):
        i = next(k for k, leaf in enumerate(leaves) if leaf is arm)
        nextStore = next(k for k in range(i, len(leaves)) if isinstance(leaves[k], DSStoreB32))
        assert any(isinstance(leaf, SBarrier) for leaf in leaves[i:nextStore]), \
            "no barrier between %s and its ds_store" % arm.getLabelName()
    firstStore = next(k for k, leaf in enumerate(leaves) if isinstance(leaf, DSStoreB32))
    assert any(isinstance(leaf, SBarrier) for leaf in leaves[:firstStore])


def _optNllTree(branchTo):
    """The no-load loop with an optimized copy in front of it: the dispatch leaves for the
    ordinary copy with the last fill still unread, then the optimized copy reads it."""
    optNllEnd = Label("OptNLL_End", "")
    done = Label("OptNLL_Done", "")
    return optNllEnd, _seq(
        _fill(),
        _tripCountCompare(),
        branchTo(optNllEnd, "GSU != 1"),
        _read(),                                        # the optimized copy
        _longJumpTo(done),
        optNllEnd,
        _read(),                                        # the ordinary copy
        done,
    )


@pytest.mark.parametrize("branchTo", [_branchTo, _longBranchTo], ids=["branch", "long-branch"])
def test_the_ordinary_no_load_loop_starts_from_the_state_at_its_dispatch(branchTo):
    optNllEnd, root = _optNllTree(branchTo)

    writer = _runPass(_waveParityKernel(), root)

    assert writer.states.overflowedResources == 0
    leaves = _flatten(root)
    i = next(k for k, leaf in enumerate(leaves) if leaf is optNllEnd)
    assert any(isinstance(leaf, SBarrier) for leaf in leaves[i:]), \
        "the ordinary copy reads the last fill without a barrier"
    assert len(_barriers(root)) == 2


@pytest.mark.parametrize("backTo", [
    lambda label: _branchTo(label, "back-edge"),
    lambda label: SLongBranchNegative(label, _LONG_BRANCH_TEMP, "back-edge"),
], ids=["branch", "long-branch"])
def test_a_loop_carried_conflict_is_seen_through_the_back_edge(backTo):
    """Read then fill: the next trip's read conflicts with this trip's fill."""
    loopBegin = Label("LoopBeginL", "")
    read = _read()
    root = _seq(loopBegin, read, _fill(), backTo(loopBegin))

    writer = _runPass(_waveParityKernel(PrefetchGlobalRead=0), root)

    assert writer.states.overflowedResources == 0
    leaves = _flatten(root)
    begin, first = (next(k for k, leaf in enumerate(leaves) if leaf is x) for x in (loopBegin, read))
    assert any(isinstance(leaf, SBarrier) for leaf in leaves[begin:first]), \
        "no barrier between the previous trip's fill and this trip's read"


def test_explicit_cluster_handoff_keeps_its_workgroup_rendezvous(_isolate_rocisa_state):
    """Wave 0 may not release peer LDS before the other waves drain reads."""
    from gpu_test_helpers import init_rocisa
    init_rocisa(target="gfx1250", wavesize=32)
    root = Module("body")
    root.add(_read())
    handoff = Module("explicit cluster handoff")
    handoff.add(SBarrier(comment="all waves release the multicast destination"))
    handoff.add(SBarrier(True, False, True))
    handoff.add(SBarrier(True, True, True))
    root.add(handoff)
    root.add(_fill())
    before = str(handoff)
    writer = _runPass(_waveParityKernel(), root)
    assert writer.states.overflowedResources == 0
    assert str(handoff) == before
    assert "s_barrier_signal -1" in before
    assert "s_barrier_wait -1" in before
