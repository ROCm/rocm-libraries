# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Hand StinkyTofu a kernel's GIR frame contract.

A loop-model kernel's contract comes from its GIR program (`LoopModel/Program`), a recorded
kernel's from the `LegacyFrame` that `Finalize` derived from its body.
"""

from ...Lowering.gir.st_contract import install_contract
from . import Mode as GirFrameMode


def attachGirFrame(writer, kernel, stModule, stinkyOptions, legacyFrame):
    """Hand StinkyTofu the GIR frame contract of `kernel`: GIR authors the contract of a loop-model
    kernel, the recorder that of a recorded one (`legacyFrame`)."""
    from ..LoopModel.Program import attachFrameContract
    if kernel.get("UseLoopModel"):
        if stinkyOptions["GirFrameMode"] != GirFrameMode.OFF:
            attachFrameContract(writer, stModule, kernel)
    elif legacyFrame is not None:
        install_contract(stModule, legacyFrame.contract)
