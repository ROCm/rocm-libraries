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
from . import Families

OFF, OBSERVE, OWN = 0, 1, 2

_FORCED = {"off": OFF, "observe": OBSERVE}

#: The legacy families whose kernels can hand their LDS ordering to GIR;
#: `StinkyTofuGirFrameOwnFamilies` may list only these.
OWNABLE_FAMILIES = frozenset({Families.TDM3})

#: The families GIR owns while `StinkyTofuGirFrameOwnFamilies` is unset, but not in a build for an
#: architecture of `DEFAULT_UNOWNED_ARCHS` (`StinkyTofuArchName`), which leaves them to the memory
#: tokens: no tdm3 kernel built for gfx1250-strict has run under GIR on hardware yet.
DEFAULT_OWNED_FAMILIES = frozenset({Families.TDM3})
DEFAULT_UNOWNED_ARCHS = frozenset({"gfx1250-strict"})


def ownedFamilies():
    """The legacy families GIR owns: those `StinkyTofuGirFrameOwnFamilies` lists, in every build,
    or while it is unset, `DEFAULT_OWNED_FAMILIES` unless the build is for one of
    `DEFAULT_UNOWNED_ARCHS`."""
    value = globalParameters.get("StinkyTofuGirFrameOwnFamilies")
    if value is None:
        archName = globalParameters.get("StinkyTofuArchName") or ""
        return frozenset() if archName in DEFAULT_UNOWNED_ARCHS else DEFAULT_OWNED_FAMILIES
    names = value.split(",") if isinstance(value, str) else value
    families = {str(name).strip().lower() for name in names} - {""}
    unknown = sorted(families - OWNABLE_FAMILIES)
    if unknown:
        raise ValueError("StinkyTofuGirFrameOwnFamilies may list only %s, not %s"
                         % (", ".join(sorted(OWNABLE_FAMILIES)), ", ".join(unknown)))
    return frozenset(families)


def ownsLegacyLds(kernel):
    """Whether GIR owns the LDS ordering of `kernel` although it is written without the loop model:
    between its first and last action GIR places the fences and the storage waits, and the
    writer's barriers there go."""
    return not kernel.get("UseLoopModel") and girFrameMode(kernel) == OWN


def keepsLegacyTripleBuffer(state):
    """Whether `state`, a solution written without the loop model, may keep TDMPlusLdsBuf's third
    LDS buffer. Its memory tokens cannot follow a three-buffer rotation: the main loop then waits on
    no tensor fill, and a wave reads a buffer before the fill lands. GIR's waits can, so the buffer
    stays when GIR owns tdm3 (`ownedFamilies`) and `state` would be a tdm3 kernel, and
    under a forced Observe, so that the recorder can describe a tdm3 kernel; that kernel serves
    analysis only."""
    forced = str(globalParameters.get("StinkyTofuGirFrameMode") or "").strip().lower()
    if forced:
        return forced == "observe"
    return Families.TDM3 in ownedFamilies() \
        and Families.classify(dict(state, NumLdsBlk=3)) == Families.TDM3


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
    a UseLoopModel kernel and a legacy kernel of a family `ownedFamilies` names, and every other
    kernel is off."""
    forced = str(globalParameters.get("StinkyTofuGirFrameMode") or "").strip().lower()
    if not forced:
        if kernel.get("UseLoopModel"):
            return OWN
        return OWN if Families.classify(kernel) in ownedFamilies() else OFF
    if forced not in _FORCED:
        raise ValueError("StinkyTofuGirFrameMode must be empty, 'off' or 'observe', not %r"
                         % globalParameters.get("StinkyTofuGirFrameMode"))
    return _FORCED[forced]
