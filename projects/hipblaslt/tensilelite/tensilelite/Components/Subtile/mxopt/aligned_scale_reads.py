# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native aligned-scale-reads emission hooks."""

from rocisa.container import vgpr
from rocisa.instruction import DSLoadB64, VAndB32, VLShiftLeftB32
from tensilelite.Components.Subtile import mxopt


from rocisa.container import DSModifiers

def aligned_scale_reads_allocate_scale_address(self):
    self._mxfp8ScaleAddress=self.vgprPool.checkOut(2,tag='mxfp8AlignedScaleGroup')

def aligned_scale_reads_reject_missing_prefetch(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"aligned-scale-reads requires native cross-tile prefetch")
    return True

def aligned_scale_reads_hoist_scale_address_and_shift(module, v, writer):
    addr=writer._mxfp8ScaleAddress
    module.add(VAndB32(dst=vgpr(addr),src0="0xfffffffc",src1=vgpr(v)))
    module.add(VAndB32(dst=vgpr(addr+1),src0=3,src1=vgpr(v)))
    module.add(VLShiftLeftB32(dst=vgpr(addr+1),shiftHex=3,src=vgpr(addr+1)))

def aligned_scale_reads_scale_byte_shift(self):
    shift=self.writer._mxfp8ScaleAddress+1
    return shift

def aligned_scale_reads_load_aligned_scale_pair(module, placement, self, vdst):
    tile=(getattr(self,'_mxfp8FixedTile',None) or 0)+placement.mtIteration
    module.add(DSLoadB64(dst=vgpr(vdst,2),src=vgpr(self.writer._mxfp8ScaleAddress),ds=DSModifiers(offset=tile*8),comment='hoisted aligned compact K-half pair'))

def aligned_scale_reads_release_scale_address(writer):
    writer.vgprPool.checkIn(writer._mxfp8ScaleAddress)



def aligned_scale_reads_validate_dependencies(printRejectionReason, state):
    """Select the reject missing prefetch path."""
    return (mxopt.enabled(
        state,
        'aligned-scale-reads',
    ) and (not (mxopt.enabled(
        state,
        'cross-tile-lds-prefetch',
    ) or (mxopt.common.common_has_n128_output(state) and mxopt.enabled(
            state,
            'mfma-lds-interleave',
        ))))) and mxopt.aligned_scale_reads.aligned_scale_reads_reject_missing_prefetch(
            printRejectionReason,
            state,
        )


def aligned_scale_reads_scale_byte_shift_applies(self):
    """Select scale byte shift for this schedule."""
    return getattr(self, '_mxfp8FixedTile', None) is not None


def aligned_scale_reads_load_aligned_scale_pair_applies(self):
    """Select load aligned scale pair for this schedule."""
    return getattr(self, '_mxfp8FixedTile', None) is not None or getattr(self, '_mxfp8AcceptedPreloop', False)
