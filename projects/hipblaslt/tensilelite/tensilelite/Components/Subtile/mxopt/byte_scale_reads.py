# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Read the exact compact-scale byte consumed by each lane."""
from rocisa.container import vgpr,DSModifiers
from rocisa.instruction import (VAndB32, VLShiftRightB32, VMulU32U24, VAddU32,
    DSLoadU8, SWaitCnt, SNop, MXMFMAInstruction)
from tensilelite.Components.Subtile import mxopt


def byte_scale_reads_n2048_gate(kernel):
    return (mxopt.variant(kernel,'byte-scale-reads') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'AIHPBLAS-5999-compact-scales') == 'n2048')


def byte_scale_reads_n2048_read(emitter,module,tile,address):
    if mxopt.enabled(emitter.kernel,'lds-ring') and mxopt.lds_ring.lds_ring_n2048_fixed_addresses_gate(emitter.kernel):
        address=emitter.writer._mxoptInvariantAddresses[-2]
        for half,destination in enumerate(emitter.vgprTilesSA[0]):
            module.add(DSLoadU8(dst=vgpr(destination),src=vgpr(address),ds=DSModifiers(offset=tile*8+half*4)))
        module.add(SWaitCnt(dscnt=0))
        return
    origin,_ = mxopt.lds_ring.lds_ring_n2048_panel_origins(emitter.kernel)
    module.add(VLShiftRightB32(dst=vgpr(address),shiftHex=6,src=vgpr('Serial')))
    module.add(VMulU32U24(dst=vgpr(address),src0=160,src1=vgpr(address)))
    module.add(VAndB32(dst=vgpr(address+1),src0=63,src1=vgpr('Serial')))
    module.add(VLShiftRightB32(dst=vgpr(address+1),shiftHex=4,src=vgpr(address+1)))
    module.add(VAddU32(dst=vgpr(address),src0=vgpr(address),src1=vgpr(address+1)))
    module.add(VAddU32(dst=vgpr(address),src0=origin,src1=vgpr(address)))
    destinations = list(emitter.vgprTilesSA[0])
    for half,destination in enumerate(destinations):
        module.add(DSLoadU8(dst=vgpr(destination),src=vgpr(address),ds=DSModifiers(offset=tile*8+half*4)))
    module.add(SWaitCnt(dscnt=0))


def byte_scale_reads_n2048_operands(groups):
    """Each half has its own byte register; select its low byte directly."""
    for group in groups:
        # Raw LDS bytes need no packed-scale VALU-to-MFMA spacing.
        group[:] = [instruction for instruction in group if not isinstance(instruction,SNop)]
        for instruction in group:
            if isinstance(instruction,MXMFMAInstruction):
                selectors=list(instruction.vop3.op_sel_hi)
                selectors[0]=0
                instruction.vop3.op_sel_hi=selectors
                instruction.mxScaleASel=0
    return groups
