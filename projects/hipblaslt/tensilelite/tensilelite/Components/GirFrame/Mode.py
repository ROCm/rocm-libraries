# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode StinkyTofu runs a kernel in: its `GirFrameMode` module option.

Off imports no contract: the kernel is ordered by the memory tokens its writer put on it. Lower
imports the contract and derives the tokens from it, then drops it. Its writer puts none on the
kernel, which comes out as one written with them. Own hands LDS ordering to GIR: its hazards order the schedule, and it
places the fences and waits. `girFrameMode` alone decides which one a kernel gets.
"""

from ...Common.GlobalParameters import globalParameters
from ...Common.Utilities import persistentSpatialCluster, printWarning
from ..DecouplePGR import dcpThickGateFromTokenPasses, pgrLevelsForTensors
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


#: The two-buffer families whose LDS ordering GIR can take over from the memory tokens;
#: `StinkyTofuGirFrameOwnFamilies` may list only these. None is open yet.
OWNABLE_FAMILIES = frozenset()

#: The families whose contract describes their memory tokens, less the kernels of
#: `notYetRecorded` and `_tokensMisname`. The rest stay Off until the recorder describes them.
LOWERED_FAMILIES = frozenset({Families.TDM2_PGR2, Families.TDM2_PGR1, Families.TDM2_EPS,
                              Families.TDM2_PAP, Families.LOCAL_WRITE})


def ownedFamilies():
    """The two-buffer families `StinkyTofuGirFrameOwnFamilies` hands to GIR."""
    value = globalParameters.get("StinkyTofuGirFrameOwnFamilies") or []
    names = value.split(",") if isinstance(value, str) else value
    families = {str(name).strip().lower() for name in names} - {""}
    unknown = sorted(families - OWNABLE_FAMILIES)
    if unknown:
        raise ValueError("StinkyTofuGirFrameOwnFamilies may list only a family GIR can take over "
                         "(%s), not %s. A kernel with three LDS buffers needs no entry."
                         % (", ".join(sorted(OWNABLE_FAMILIES)) or "none yet", ", ".join(unknown)))
    return frozenset(families)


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


def notYetRecorded(kernel):
    """Whether `kernel`, of a family in LOWERED_FAMILIES, is one the recorder was not tried on, so
    that a contract may not explain its tokens: one for another ISA than gfx1250 and gfx1251."""
    return tuple(kernel["ISA"]) not in _LOWERED_ISAS


def girFrameMode(kernel):
    """The mode of `kernel`.

    GIR owns a UseLoopModel kernel, whose writer leaves the main loop's fences to it, and a kernel
    with three LDS buffers, which no token can order. A kernel the contract describes is lowered to
    tokens, unless `StinkyTofuGirFrameOwnFamilies` hands its family to GIR on an ISA of
    `_OWNED_ISAS`; any other keeps its writer's. `StinkyTofuGirFrameMode` "off" turns every kernel
    off, and "lower" only ignores that list: a kernel that cannot be lowered keeps its mode."""
    forced = forcedMode()
    if forced == OFF:
        return OFF
    if kernel.get("UseLoopModel"):
        return OWN
    if not _isStinkyTofuO3(kernel):
        return OFF
    if (kernel.get("NumLdsBlk") or 0) >= 3:
        return OWN
    family, owned = Families.classify(kernel), ownedFamilies()
    if family not in LOWERED_FAMILIES or notYetRecorded(kernel) or _tokensMisname(kernel):
        return OFF
    if forced is None and family in owned and tuple(kernel["ISA"]) in _OWNED_ISAS:
        return OWN
    return LOWER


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
    stays when `state` would be a tdm3 kernel GIR can order. A forced mode writes every kernel
    with tokens, so it falls back to two buffers there. So does a sparse kernel: the writer keeps no
    base read address of the metadata to rebuild its cursor from."""
    return forcedMode() is None and not (state.get("ProblemType") or {}).get("Sparse") \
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
