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
from ..DecouplePGR import pgrLevelsForTensors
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


#: The legacy families whose kernels can hand their LDS ordering to GIR;
#: `StinkyTofuGirFrameOwnFamilies` may list only these.
OWNABLE_FAMILIES = frozenset({Families.TDM3})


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


#: Element types whose LDS reads are `ds_load_tr6` (transposed six-bit reads). The recorder does
#: not describe those reads yet, so a kernel with one of them as an operand is left to the tokens.
SIX_BIT_LDS_TYPES = frozenset({"F6", "B6"})


def readsSixBitLds(state):
    problemType = state["ProblemType"]
    return any(str(problemType.get(key)) in SIX_BIT_LDS_TYPES for key in ("DataTypeA", "DataTypeB"))


def ownable(state):
    """Whether GIR can own the LDS ordering of `state`, a solution or kernel written without the
    loop model, as far as its family does not already say.

    GIR's fences are scheduled by StinkyTofu's O3 pipeline (ScheduleIterAlg 4) at PGR2 on gfx1250,
    and they order more than one wave. The frame analysis counts only the waves of MIWaveGroup, so
    the waves LocalSplitU and WaveSplitK add along K would get no cross-wave fence. The ring turns
    once per trip only with one loop body, which HalfPLR, ExpandPointerSwap,
    UnrollLoopSwapGlobalReadOrder 1 and DirectToVgpr each double or triple, and decoupled PGR,
    TDMSplit and PrefetchAcrossPersistent rotate their buffers otherwise. A fused all-to-all kernel
    passes its election ticket through LDS without the recorder, so its region holds LDS accesses
    the contract does not describe.

    Three more are left to the tokens, each a kernel the recorder or the fence placement does not
    yet order: a six-bit operand (`readsSixBitLds`), and a TDM store staged through LDS
    (`_TDMStoreLdsOffset`, the one kernel the tdm_store configs hit the WAR-merge abort on)."""
    from ...SolutionStructs.Problem import isFusedA2A  # SolutionStructs imports this module
    return tuple(state["ISA"]) == (12, 5, 0) \
        and state["_ScheduleIterAlg"] == 0 and state["_StinkyTofuOptLevel"] == 3 \
        and state["PrefetchGlobalRead"] == 2 \
        and state["NumThreads"] > state["WavefrontSize"] \
        and state["LocalSplitU"] == 1 and not state.get("WaveSplitK") \
        and not state["HalfPLR"] and not state["ExpandPointerSwap"] \
        and state["UnrollLoopSwapGlobalReadOrder"] != 1 \
        and not state["DirectToVgprA"] and not state["DirectToVgprB"] \
        and not pgrLevelsForTensors(state)[0] and not state["TDMSplit"] \
        and not state["PrefetchAcrossPersistent"] \
        and not isFusedA2A(state["ProblemType"]) \
        and not readsSixBitLds(state) \
        and not state.get("_TDMStoreLdsOffset", 0)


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
    only."""
    forced = forcedMode()
    if forced is not None:
        return forced == OBSERVE
    return Families.TDM3 in ownedFamilies() \
        and Families.classify(dict(state, NumLdsBlk=3)) == Families.TDM3 and ownable(state)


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
    return OWN if Families.classify(kernel) in ownedFamilies() and ownable(kernel) else OFF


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
