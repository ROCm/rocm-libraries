# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode StinkyTofu runs a kernel in: its `GirFrameMode` module option.

Off imports no contract: the kernel is ordered by the memory tokens its writer put on it. Lower
imports the contract and derives the tokens from it, then drops it. Its writer puts none on the
kernel, which comes out as one written with them. Own hands LDS ordering to GIR: its hazards order
the schedule, and it places the fences and waits.

The solution parameter GirFrameMode asks for one of them, or leaves the choice to `selectMode` (-1).
`whyNot` alone says which modes a solution can be written in: Solution rejects one that asks for a
mode it cannot have, and stores the mode of the rest in `_GirFrameMode`, which `girFrameMode` reads.
"""

from ...Common.GlobalParameters import globalParameters
from ...Common.Utilities import persistentSpatialCluster, printWarning
from ..DecouplePGR import (dcpThickGateFromTokenPasses, decoupledSingleBuffered,
                           pgrLevelsForTensors)
from . import Families

OFF, LOWER, OWN = 0, 1, 2
#: What a digest or a report calls each mode.
MODE_NAMES = {OFF: "off", LOWER: "lower", OWN: "own"}

_FORCED = {"off": OFF, "lower": LOWER}


def forcedMode():
    """The mode `StinkyTofuGirFrameMode` asks for, OFF or LOWER, or None when it is left empty. Any
    other value is an error."""
    value = str(globalParameters.get("StinkyTofuGirFrameMode") or "").strip().lower()
    if not value:
        return None
    if value not in _FORCED:
        raise ValueError("StinkyTofuGirFrameMode must be empty, 'off' or 'lower', not %r"
                         % globalParameters.get("StinkyTofuGirFrameMode"))
    return _FORCED[value]


#: The families whose contract describes their memory tokens, less the kernels `whyNot` refuses. The
#: rest stay Off until the recorder describes them.
LOWERED_FAMILIES = frozenset({Families.TDM2_PGR2, Families.TDM2_PGR1, Families.TDM2_EPS,
                              Families.TDM2_PAP, Families.LOCAL_WRITE})


def _isStinkyTofuO3(kernel):
    """Whether StinkyTofu's O3 pipeline (ScheduleIterAlg 4) schedules `kernel`. Nothing else reads
    a contract."""
    return kernel.get("_ScheduleIterAlg") == 0 and kernel.get("_StinkyTofuOptLevel") == 3


def readsTokens(kernel):
    """Whether anything reads the LDS buffers `kernel`'s instructions name, the barrier planner or
    StinkyTofu: at O3, at every level where the DCP token gate rebuilds barriers and waits from
    them, and where `DisableSTWaitCnt` is off and StinkyTofu inserts the waits of every kernel."""
    return _isStinkyTofuO3(kernel) or dcpThickGateFromTokenPasses(kernel) \
        or not globalParameters.get("DisableSTWaitCnt", True)


def writesTokens(kernel):
    """Whether the instructions of `kernel` carry memory tokens: where something reads them and the
    contract does not give them back to StinkyTofu (Lower), and in a UseLoopModel kernel, whose
    writer takes them from GIR."""
    return bool(kernel.get("UseLoopModel")) \
        or (readsTokens(kernel) and girFrameMode(kernel) != LOWER)


def _tokensMisname(kernel):
    """Whether a fill of `kernel` carries the token of a buffer it does not write, so that a contract
    that tells the truth cannot give the token back. PrefetchAcrossPersistent fills the next tile's
    first buffer: in a spatial cluster its token names another one, which keeps the token planner
    from adding a barrier to the handshake ahead of it (`_papWriteToken`), and HalfPLR emits it once
    for all copies of the loop body, though the buffer depends on the copy that jumps there. With
    ReuseAcrossPersistent that fill lies behind the region StinkyTofu analyses."""
    return bool(kernel.get("PrefetchAcrossPersistent")) \
        and (bool(kernel.get("HalfPLR")) or persistentSpatialCluster(kernel)
             or bool(kernel.get("ReuseAcrossPersistent")))


#: The ISAs the recorder was tried on, and those GIR may own a kernel written without the loop model
#: on. Lower needs no hardware to check, since it changes no kernel; Own does.
_LOWERED_ISAS = frozenset({(12, 5, 0), (12, 5, 1)})
_OWNED_ISAS = frozenset({(12, 5, 0)})

#: The families whose PrefetchAcrossPersistent kernels GIR can order, with the PrefetchGlobalRead
#: levels it can order each at, less the kernels `_whyNotOwn` refuses. Decoupled PGR and a kernel
#: with three buffers have rules of their own, `_whyNotOwn` and `_girOrdersThreeBuffers`.
_OWNED_PAP_PGR = {Families.TDM2_PAP: (1, 2), Families.TDM2_EPS: (1,)}


def _whyNotOwn(state, family):
    """Why GIR cannot order the two LDS buffers of `state`, a kernel of `family` written without the
    loop model at StinkyTofu O3, or None when it can.

    Decoupled PGR gives A and B rings of their own, which GIR can follow where one side has two
    buffers and the other one. With one descriptor set for both, its tokens are all 0 and name no
    buffer, so it cannot be lowered.

    PrefetchAcrossPersistent fills the next tile's first buffer in the last no-load loop, and that
    tile branches past its own first fill. GIR sees the two tiles as one region without the edge
    between them. The fence and the storage wait it places for the first fill lie behind the join of
    both paths, so they serve the tile that was prefetched as well. HalfPLR jumps out of a copy of
    its loop body to that fill and back, and which buffer it writes depends on the copy, so each copy
    has a fill of its own in a kernel GIR owns. ReuseAcrossPersistent fills behind each of its two
    copies of the compute section, and which buffer that is depends on how many k-tiles ran, so the
    fill is named as every buffer. Where no no-load loop follows, the region would end ahead of the
    fill; `Finalize.takeTrailingFills` puts it in.

    The frame analysis does not count the waves of WaveSplitK, and the accesses of fused
    all-to-all's election ticket name no buffer."""
    from ...SolutionStructs.Problem import isFusedA2A  # SolutionStructs imports this module
    if tuple(state["ISA"]) not in _OWNED_ISAS:
        return "GIR was not tried as the owner of a kernel on this ISA"
    if family == Families.DCP:
        if not decoupledSingleBuffered(state) or state.get("PrefetchAcrossPersistent"):
            return "GIR orders decoupled PGR with two LDS buffers on one side and one on the other, " \
                "without PrefetchAcrossPersistent"
    elif family not in _OWNED_PAP_PGR or not state.get("PrefetchAcrossPersistent"):
        return "GIR cannot order the %s family yet" % family
    elif state["PrefetchGlobalRead"] not in _OWNED_PAP_PGR[family]:
        return "GIR cannot order the %s family at PrefetchGlobalRead %s" \
            % (family, state["PrefetchGlobalRead"])
    if state.get("WaveSplitK") or isFusedA2A(state["ProblemType"]):
        return "GIR does not follow the waves of WaveSplitK or the ticket of fused all-to-all"
    return None


def requestedMode(state):
    """The mode `state`'s GirFrameMode parameter asks for, or None when it leaves the choice (-1)."""
    value = state.get("GirFrameMode", -1)
    return None if value in (None, -1) else value


def whyNot(state, mode):
    """Why `state`, a settled solution or kernel, cannot be written in `mode`, or None when it can."""
    if state.get("UseLoopModel"):
        return None if mode == OWN else "its loop-model writer leaves the main loop's fences to GIR"
    threeBuffers = (state.get("NumLdsBlk") or 0) >= 3
    if mode == OFF:
        return "no memory token can order three LDS buffers" if threeBuffers else None
    if not _isStinkyTofuO3(state):
        return "only StinkyTofu's O3 pipeline reads a GIR frame contract"
    if threeBuffers:
        return None if mode == OWN else "no memory token can order three LDS buffers"
    family = Families.classify(state)
    if mode == OWN:
        return _whyNotOwn(state, family)
    if family not in LOWERED_FAMILIES:
        return "the GIR frame recorder does not describe the %s family yet" % family
    if tuple(state["ISA"]) not in _LOWERED_ISAS:
        return "the GIR frame recorder was not tried on this ISA"
    if _tokensMisname(state):
        return "a fill of it carries the token of a buffer it does not write"
    return None


def selectMode(state):
    """The mode of `state`, a settled solution or kernel: the one it asks for, else the first of
    Lower and Own that it can be written in, else Off. `StinkyTofuGirFrameMode` overrides that for
    comparing code: "off" for every kernel, and "lower" keeps one on tokens that Lower cannot take
    but tokens can order."""
    forced = forcedMode()
    if forced == OFF:
        return OFF
    requested = requestedMode(state)
    if requested is not None:
        return requested
    order = (LOWER, OFF, OWN) if forced == LOWER else (LOWER, OWN)
    return next((mode for mode in order if whyNot(state, mode) is None), OFF)


def girFrameMode(kernel):
    """The mode `kernel` is written in: `_GirFrameMode`, which Solution settles once the rest of the
    solution is. A kernel that did not come from Solution has none, and gets what Solution would
    settle."""
    settled = kernel.get("_GirFrameMode")
    return selectMode(kernel) if settled is None else settled


def ownsLegacyLds(kernel):
    """Whether GIR owns the LDS ordering of `kernel` although it is written without the loop model:
    between its first and last action GIR places the fences and the storage waits, and the
    writer's barriers there go."""
    return not kernel.get("UseLoopModel") and girFrameMode(kernel) == OWN


def _girOrdersThreeBuffers(state):
    """Whether GIR can order three rotating LDS buffers in `state`, a solution or kernel written
    without the loop model, as far as its family does not already say.

    GIR's fences are scheduled by StinkyTofu's O3 pipeline (ScheduleIterAlg 4) at PGR2 on gfx1250,
    and they order more than one wave. The frame analysis counts the waves LocalSplitU adds along K
    (`ModuleOptions::numWaves`), so they get cross-wave fences too. It does not count those of
    WaveSplitK, which stays out. The ring turns once per trip only with one loop body, which
    HalfPLR, ExpandPointerSwap, UnrollLoopSwapGlobalReadOrder 1 and DirectToVgpr each double or
    triple, and decoupled PGR, TDMSplit and PrefetchAcrossPersistent rotate their buffers
    otherwise.

    For three features the description explains their tokens but orders nothing. TDMStoreInst stages
    the D tile over the main-loop buffers, and its accesses name the one buffer their token does. It
    is tested by the parameter, not by `_TDMStoreLdsOffset`: Solution settles that offset only after
    `keepsLegacyTripleBuffer` has decided the third buffer. Fused all-to-all passes its election
    ticket through LDS without a token, and the accesses name no buffer. ReuseAcrossPersistent emits
    a first and a reuse copy of the compute section, whose accesses name fixed buffers."""
    from ...SolutionStructs.Problem import isFusedA2A  # SolutionStructs imports this module
    return _isStinkyTofuO3(state) and tuple(state["ISA"]) in _OWNED_ISAS \
        and not state.get("TDMStoreInst") and not isFusedA2A(state["ProblemType"]) \
        and not state.get("ReuseAcrossPersistent") \
        and state["PrefetchGlobalRead"] == 2 \
        and state["NumThreads"] > state["WavefrontSize"] \
        and not state.get("WaveSplitK") \
        and not state["HalfPLR"] and not state["ExpandPointerSwap"] \
        and state["UnrollLoopSwapGlobalReadOrder"] != 1 \
        and not state["DirectToVgprA"] and not state["DirectToVgprB"] \
        and not pgrLevelsForTensors(state)[0] and not state["TDMSplit"] \
        and not state["PrefetchAcrossPersistent"]


def keepsLegacyTripleBuffer(state):
    """Whether `state`, a solution written without the loop model, may keep TDMPlusLdsBuf's third
    LDS buffer. Its memory tokens cannot follow a three-buffer rotation: the main loop then waits on
    no tensor fill, and a wave reads a buffer before the fill lands. GIR's waits can, so the buffer
    stays when `state` would be a tdm3 kernel GIR can order.

    A kernel written with tokens, by a forced mode or because its solution asks for Off or Lower,
    falls back to two buffers. So does a sparse kernel: the writer keeps no base read address of the
    metadata to rebuild its cursor from."""
    return forcedMode() is None and requestedMode(state) in (None, OWN) \
        and not (state.get("ProblemType") or {}).get("Sparse") \
        and Families.classify(dict(state, NumLdsBlk=3)) == Families.TDM3 \
        and _girOrdersThreeBuffers(state)


_warnedForcedLoopModel = False


def warnForcedLoopModel(kernel):
    """Warn, once a process, when `kernel` is a UseLoopModel kernel written under a forced Off. Its
    writer leaves the main loop's LDS barriers to GIR, which places them only when it owns the
    kernel, so the kernel races on hardware."""
    global _warnedForcedLoopModel
    if _warnedForcedLoopModel or not kernel.get("UseLoopModel") or girFrameMode(kernel) == OWN:
        return
    _warnedForcedLoopModel = True
    printWarning("StinkyTofuGirFrameMode=off writes UseLoopModel kernels without the LDS barriers "
                 "their writer leaves to GIR: such a kernel races on hardware. It serves codegen "
                 "comparison only; leave StinkyTofuGirFrameMode empty for a kernel that runs.")
