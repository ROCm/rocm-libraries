# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Hand StinkyTofu a kernel's GIR frame contract, and write what shows the frame.

A loop-model kernel's contract comes from its GIR program (`LoopModel/Program`), a recorded
kernel's from the `LegacyFrame` that `Finalize` derived from its body. With
`StinkyTofuGirFrameDumpDir` set, a recorded kernel writes the frontend half of the GIR frame
differential next to the backend half StinkyTofu writes, and `FrameDiff` compares the two.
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
    that of a recorded one (`legacyFrame`)."""
    from ..LoopModel.Program import attachFrameContract
    from .LegacyDump import writeLegacyFrameDump
    if kernel.get("UseLoopModel"):
        if stinkyOptions["GirFrameMode"] != GirFrameMode.OFF:
            attachFrameContract(writer, stModule, kernel)
    elif legacyFrame is not None:
        install_contract(stModule, legacyFrame.contract)
        if dumpPaths:
            writeLegacyFrameDump(kernel, legacyFrame, dumpPaths[0])
