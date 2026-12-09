# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Hand StinkyTofu a kernel's GIR frame contract, and write what shows the frame.

A loop-model kernel's contract comes from its GIR program (`LoopModel/Program`), a recorded
kernel's from the `LegacyFrame` that `Finalize` derived from its body. With
`StinkyTofuGirFrameDumpDir` set, a recorded kernel writes the frontend half of the GIR frame
differential next to the backend half StinkyTofu writes, and `FrameDiff` compares the two. With
`OutputLoopIR` set, a recorded kernel's frame is also kept as `.gir` text, which
TensileCreateLibrary writes where it writes a loop-model kernel's GIR.
"""

import os

from ...Common.GlobalParameters import globalParameters
from ...Lowering.gir.st_contract import install_contract
from . import Mode as GirFrameMode
from .Recorder import recordsKernel


def frameDumpPaths(kernel, splitGSU, stinkyOptions):
    """`(frontend, backend)` paths of this kernel's GIR frame dump, or None, and StinkyTofu's
    backend path set in `stinkyOptions`.

    None when the dump is off, when the kernel carries no contract, or when StinkyTofu runs no GIR
    frame pass: they run in its region pipeline, which a nonzero OptLevel or wait insertion turns
    on. Both files are removed first, because StinkyTofu appends one section per region function
    it analyses and a stale file would carry the previous run's sections."""
    directory = str(globalParameters.get("StinkyTofuGirFrameDumpDir") or "")
    regionPipeline = stinkyOptions["OptLevel"] != 0 or stinkyOptions["EnableWaitCntInsertion"]
    if not (directory and regionPipeline and recordsKernel(kernel)):
        return None
    from ...SolutionStructs.Naming import getKernelFileBase
    os.makedirs(directory, exist_ok=True)
    base = os.path.join(directory, getKernelFileBase(splitGSU, kernel))
    paths = (base + ".frontend.gfd", base + ".backend.gfd")
    for path in paths:
        if os.path.exists(path):
            os.remove(path)
    stinkyOptions["GirFrameDumpPath"] = paths[1]
    return paths


def attachGirFrame(writer, kernel, stModule, stinkyOptions, dumpPaths, legacyFrame):
    """Hand StinkyTofu the GIR frame contract of `kernel`, and write the frontend half of its frame
    dump when `dumpPaths` names one: GIR authors the contract of a loop-model kernel, the recorder
    that of a recorded one (`legacyFrame`). With `OutputLoopIR` set, a recorded kernel's frame is
    also kept as `.gir` text (`recordedGirTextCached`)."""
    from ..LoopModel.Program import attachFrameContract
    from .LegacyDump import girText, writeLegacyFrameDump
    if kernel.get("UseLoopModel"):
        if stinkyOptions["GirFrameMode"] != GirFrameMode.OFF:
            attachFrameContract(writer, stModule, kernel)
    elif legacyFrame is not None:
        install_contract(stModule, legacyFrame.contract)
        if dumpPaths:
            writeLegacyFrameDump(kernel, legacyFrame, dumpPaths[0])
        if globalParameters.get("OutputLoopIR", False):
            # Text, not the frame: the frame holds the kernel's instructions.
            try:
                text = girText(legacyFrame)
            except Exception as e:
                text = "# GIR unavailable (dump error): %s\n" % e
            writer._recordedGirCache = (writer.states.kernelName, text)


def recordedGirTextCached(writer):
    """The `.gir` text of the recorded kernel `writer` is writing, or None when it kept none."""
    cache = getattr(writer, "_recordedGirCache", None)
    name = getattr(getattr(writer, "states", None), "kernelName", None)
    return cache[1] if (cache and name and cache[0] == name) else None
