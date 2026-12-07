# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode StinkyTofu runs a kernel in: its `GirFrameMode` module option.

Off imports no contract. Observe imports the contract, dumps it and checks its edges, then drops
it before anything could read it, so the kernel comes out exactly as with Off; only a forced
Observe keeps TDMPlusLdsBuf's third LDS buffer (`keepsLegacyTripleBuffer`). Own hands LDS ordering
to GIR: its hazards order the schedule, and it places the fences and waits.
"""

from ...Common.GlobalParameters import globalParameters

OFF, OBSERVE, OWN = 0, 1, 2

_FORCED = {"off": OFF, "observe": OBSERVE}


def keepsLegacyTripleBuffer(state):
    """Whether `state`, a solution written without the loop model, may keep TDMPlusLdsBuf's third
    LDS buffer. Its memory tokens cannot follow a three-buffer rotation: the main loop then waits on
    no tensor fill, and a wave reads a buffer before the fill lands. Only a forced Observe keeps it,
    so that the recorder can describe a tdm3 kernel; that kernel serves analysis only."""
    forced = str(globalParameters.get("StinkyTofuGirFrameMode") or "").strip().lower()
    return forced == "observe"


def girFrameMode(kernel):
    """The mode of `kernel`. `StinkyTofuGirFrameMode` forces "off" or "observe"; left empty, a
    UseLoopModel kernel is owned by GIR and every other kernel is off."""
    forced = str(globalParameters.get("StinkyTofuGirFrameMode") or "").strip().lower()
    if not forced:
        return OWN if kernel.get("UseLoopModel") else OFF
    if forced not in _FORCED:
        raise ValueError("StinkyTofuGirFrameMode must be empty, 'off' or 'observe', not %r"
                         % globalParameters.get("StinkyTofuGirFrameMode"))
    return _FORCED[forced]
