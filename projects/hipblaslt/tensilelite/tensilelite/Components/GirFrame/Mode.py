# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode StinkyTofu runs a kernel in: its `GirFrameMode` module option.

Off imports no contract. Observe imports the contract, dumps it and checks its edges, then drops
it before anything could read it, so the kernel comes out exactly as with Off; only a forced
Observe keeps TDMPlusLdsBuf's third LDS buffer (`keepsLegacyTripleBuffer`), and a kernel that keeps
it races (`warnObservedTripleBuffer`). Own hands LDS ordering to GIR: its hazards order the
schedule, and it places the fences and waits.
"""

from ...Common.GlobalParameters import globalParameters
from ...Common.Utilities import printWarning
from ..DecouplePGR import decoupledSingleBuffered, pgrLevelsForTensors
from . import Families

OFF, OBSERVE, OWN = 0, 1, 2

_FORCED = {"off": OFF, "observe": OBSERVE}


def forcedMode():
    """The mode `StinkyTofuGirFrameMode` forces on every kernel, OFF or OBSERVE, or None when it is
    left empty. Any other value is an error."""
    value = str(globalParameters.get("StinkyTofuGirFrameMode") or "").strip().lower()
    if not value:
        return None
    if value not in _FORCED:
        raise ValueError("StinkyTofuGirFrameMode must be empty, 'off' or 'observe', not %r"
                         % globalParameters.get("StinkyTofuGirFrameMode"))
    return _FORCED[value]


#: The PrefetchGlobalRead levels at which GIR can order each legacy family it can own.
_OWNABLE_PGR = {Families.TDM3: (2,), Families.TDM2_PGR1: (0, 1), Families.TDM2_PGR2: (2,),
                Families.TDM2_EPS: (1, 2), Families.TDM2_PAP: (1, 2),
                Families.LOCAL_WRITE: (0, 1, 2), Families.DCP: (1,)}

#: The legacy families whose kernels can hand their LDS ordering to GIR;
#: `StinkyTofuGirFrameOwnFamilies` may list only these.
OWNABLE_FAMILIES = frozenset(_OWNABLE_PGR)


def ownedFamilies():
    """The legacy families `StinkyTofuGirFrameOwnFamilies` hands to GIR."""
    value = globalParameters.get("StinkyTofuGirFrameOwnFamilies") or []
    names = value.split(",") if isinstance(value, str) else value
    families = {str(name).strip().lower() for name in names} - {""}
    unknown = sorted(families - OWNABLE_FAMILIES)
    if unknown:
        raise ValueError("StinkyTofuGirFrameOwnFamilies may list only %s, not %s"
                         % (", ".join(sorted(OWNABLE_FAMILIES)), ", ".join(unknown)))
    return frozenset(families)


def ownershipBlockers(state, family=None):
    """Name each reason why GIR cannot own the LDS ordering of `state`, a solution or kernel written
    without the loop model, as a kernel of `family`, by default the family `state` is in.

    GIR's fences are scheduled by StinkyTofu's O3 pipeline (ScheduleIterAlg 4) on gfx1250: tdm3 and
    tdm2_pgr2 at PGR2, tdm2_pgr1 up to PGR1, tdm2_eps and tdm2_pap at PGR1 and PGR2, local_write at
    each of the three, dcp at the only pair of levels it has. A PGR0 kernel prefetches no tile ahead
    of its loop, so the region StinkyTofu analyses would be its loop body alone, without the back
    edge; `takeLoopEntry` puts the loop's label into it. A kernel of one wave has no other wave to
    order and gets waits only. The frame analysis counts the waves
    LocalSplitU adds along K (`ModuleOptions::numWaves`), so they get cross-wave fences too.

    Below O3 StinkyTofu neither schedules nor places waits, decoupled PGR aside: the writer's own
    waits and barriers order the kernel, and nothing reads its memory tokens. Solution rejects
    WaveSplitK, DirectToVgpr and TDMSplit for every kernel GIR could own, so none of them is asked
    about here.

    The ring turns once per trip only with one loop body. HalfPLR has three, each of which swaps
    the addresses, so a trip turns the ring three times and GIR counts the swaps. It follows the two
    bodies of ExpandPointerSwap on two buffers, tdm2_eps, local_write and dcp, but not on three, nor
    the bodies of DirectToVgpr. The two bodies of UnrollLoopSwapGlobalReadOrder 1 each swap the addresses too,
    which brings two buffers back to where the trip began but not three. TDMSplit rotates
    its buffers otherwise. Decoupled PGR gives A and B rings of their own; the writer has one pair
    of them, two buffers and one, and no other is asked for.

    PrefetchAcrossPersistent fills the next tile's first buffer in the last no-load loop, and that
    tile branches past its own first fill. GIR sees the two tiles as one region without the edge
    between them. The fence and the storage wait it places for the first fill lie behind the join of
    both paths, so they serve the tile that was prefetched as well. HalfPLR emits that fill once
    for all copies of its loop body, behind the loop: which buffer it writes depends on the copy
    that jumps to it, and the region ends before it, so the two together stay out.

    ReuseAcrossPersistent emits the compute section twice, a first and a reuse copy, each of which
    sets its LDS addresses and unrolls its main loop. The swaps lie in no loop, so every access keeps
    the buffer it goes to and needs no generation. With PrefetchAcrossPersistent the reuse copy fills
    the next tile's first buffer behind the region, so the two together stay out."""
    family = Families.classify(state) if family is None else family
    if family not in _OWNABLE_PGR:
        yield "family %s" % family
    if tuple(state["ISA"]) != (12, 5, 0):
        yield "ISA"
    if state["_ScheduleIterAlg"] != 0 or state["_StinkyTofuOptLevel"] != 3:
        yield "not StinkyTofu O3"
    if state["PrefetchGlobalRead"] not in _OWNABLE_PGR.get(family, (state["PrefetchGlobalRead"],)):
        yield "PrefetchGlobalRead %s" % state["PrefetchGlobalRead"]
    if state["ExpandPointerSwap"] and family not in (Families.TDM2_EPS, Families.LOCAL_WRITE,
                                                  Families.DCP):
        yield "ExpandPointerSwap"
    if state["UnrollLoopSwapGlobalReadOrder"] == 1 and family == Families.TDM3:
        yield "UnrollLoopSwapGlobalReadOrder"
    if state.get("PrefetchAcrossPersistent") and state.get("HalfPLR"):
        yield "HalfPLR with PrefetchAcrossPersistent"
    if pgrLevelsForTensors(state)[0] and not decoupledSingleBuffered(state):
        yield "decoupled PGR"
    if state.get("ReuseAcrossPersistent") and state.get("PrefetchAcrossPersistent"):
        yield "ReuseAcrossPersistent with PrefetchAcrossPersistent"


def ownable(state, family=None):
    """Whether GIR can own the LDS ordering of `state` as a kernel of `family`: nothing blocks it
    (`ownershipBlockers`). Solution asks about tdm3 before it settles NumLdsBlk, and the first
    blocker answers, so a state of another architecture needs no gfx1250 parameter."""
    return next(ownershipBlockers(state, family), None) is None


def ownsLegacyLds(kernel):
    """Whether GIR owns the LDS ordering of `kernel` although it is written without the loop model:
    between its first and last action GIR places the fences and the storage waits, and the
    writer's barriers there go."""
    return not kernel.get("UseLoopModel") and girFrameMode(kernel) == OWN


def keepsLegacyTripleBuffer(state):
    """Whether `state`, a solution written without the loop model, may keep TDMPlusLdsBuf's third
    LDS buffer. Its memory tokens cannot follow a three-buffer rotation: the main loop then waits on
    no tensor fill, and a wave reads a buffer before the fill lands. GIR's waits can, so the buffer
    stays when GIR would own `state` as a tdm3 kernel (`ownedFamilies`, `ownable`), and under a
    forced Observe, so that the recorder can describe a tdm3 kernel; that kernel serves analysis
    only. A sparse kernel goes back to two: the writer keeps no base read address of the metadata to
    rebuild its cursor from."""
    if (state.get("ProblemType") or {}).get("Sparse"):
        return False
    forced = forcedMode()
    if forced is not None:
        return forced == OBSERVE
    return Families.TDM3 in ownedFamilies() \
        and Families.classify(dict(state, NumLdsBlk=3)) == Families.TDM3 \
        and ownable(state, Families.TDM3)


_warnedObservedTripleBuffer = False


def warnObservedTripleBuffer(kernel):
    """Warn, once a process, when `kernel` is a tdm3 kernel written under a forced Observe. It keeps
    TDMPlusLdsBuf's third LDS buffer (`keepsLegacyTripleBuffer`), but Observe drops the contract
    that the fences and waits ordering that buffer are derived from, so the kernel races on
    hardware."""
    global _warnedObservedTripleBuffer
    if _warnedObservedTripleBuffer or kernel.get("UseLoopModel") \
            or girFrameMode(kernel) != OBSERVE or Families.classify(kernel) != Families.TDM3:
        return
    _warnedObservedTripleBuffer = True
    printWarning("StinkyTofuGirFrameMode=observe keeps the third LDS buffer of a tdm3 kernel but "
                 "drops the GIR frame contract that orders it: the kernel waits on no tensor fill "
                 "and races on hardware. It serves analysis only; leave StinkyTofuGirFrameMode "
                 "empty for a kernel that runs.")


def girFrameMode(kernel):
    """The mode of `kernel`. `StinkyTofuGirFrameMode` forces "off" or "observe"; left empty, GIR owns
    a UseLoopModel kernel and a legacy kernel of a family in `StinkyTofuGirFrameOwnFamilies` that
    it can own (`ownable`), and every other kernel is off."""
    forced = forcedMode()
    if forced is not None:
        return forced
    if kernel.get("UseLoopModel"):
        return OWN
    family = Families.classify(kernel)
    return OWN if family in ownedFamilies() and ownable(kernel, family) else OFF


_warnedForcedLoopModel = False


def warnForcedLoopModel(kernel):
    """Warn, once a process, when `kernel` is a UseLoopModel kernel written under a forced Off or
    Observe. Its writer leaves the main loop's LDS barriers to GIR, which places them only when it
    owns the kernel, so the kernel races on hardware."""
    global _warnedForcedLoopModel
    if _warnedForcedLoopModel or not kernel.get("UseLoopModel"):
        return
    mode = girFrameMode(kernel)
    if mode == OWN:
        return
    _warnedForcedLoopModel = True
    printWarning("StinkyTofuGirFrameMode=%s writes UseLoopModel kernels without the LDS barriers "
                 "their writer leaves to GIR: such a kernel races on hardware. It serves codegen "
                 "comparison only; leave StinkyTofuGirFrameMode empty for a kernel that runs."
                 % ("off" if mode == OFF else "observe"))
