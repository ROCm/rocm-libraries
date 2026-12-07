# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode StinkyTofu runs a kernel in: its `GirFrameMode` module option.

Off imports no contract. Observe imports the contract, dumps it and checks its edges, then drops
it before anything could read it, so the kernel comes out exactly as with Off; only a forced
Observe keeps TDMPlusLdsBuf's third LDS buffer (`keepsLegacyTripleBuffer`). Own hands LDS ordering
to GIR: its hazards order the schedule, and it places the fences and waits.

A legacy kernel with three LDS buffers that `GirContract.py` orders is owned too: KernelWriter sets
Own for it once that contract exists, and a forced mode turns the contract off (`forced`).
"""

from ...Common.GlobalParameters import globalParameters
from ...Common.Utilities import printWarning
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


def ownsLegacyLds(kernel):
    """Whether GIR owns the LDS ordering of `kernel` although it is written without the loop model:
    between its first and last action GIR places the fences and the storage waits, and the
    writer's barriers there go."""
    return not kernel.get("UseLoopModel") and girFrameMode(kernel) == OWN


def keepsLegacyTripleBuffer(state):
    """Whether `state`, a solution written without the loop model, may keep TDMPlusLdsBuf's third
    LDS buffer. Its memory tokens cannot follow a three-buffer rotation: the main loop then waits on
    no tensor fill, and a wave reads a buffer before the fill lands. GIR's waits can, so the buffer
    stays when `StinkyTofuGirFrameOwnFamilies` owns tdm3 and `state` would be a tdm3 kernel, and
    under a forced Observe, so that the recorder can describe a tdm3 kernel; that kernel serves
    analysis only."""
    forced = forcedMode()
    if forced is not None:
        return forced == OBSERVE
    return Families.TDM3 in ownedFamilies() \
        and Families.classify(dict(state, NumLdsBlk=3)) == Families.TDM3


def girFrameMode(kernel):
    """The mode of `kernel`. `StinkyTofuGirFrameMode` forces "off" or "observe"; left empty, GIR owns
    a UseLoopModel kernel and a legacy kernel of a family in `StinkyTofuGirFrameOwnFamilies`, and
    every other kernel is off."""
    forced = forcedMode()
    if forced is not None:
        return forced
    if kernel.get("UseLoopModel"):
        return OWN
    return OWN if Families.classify(kernel) in ownedFamilies() else OFF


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


def forced():
    """Whether `StinkyTofuGirFrameMode` forces a mode on every kernel."""
    return forcedMode() is not None
