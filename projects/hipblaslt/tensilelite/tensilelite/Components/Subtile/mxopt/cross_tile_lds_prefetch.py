# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native cross-tile-lds-prefetch emission hooks."""

from rocisa.code import Module
from rocisa.container import vgpr, DSModifiers
from rocisa.instruction import (DSLoadU8, DSLoadB32, VMulU32U24, MFMAInstruction, MXMFMAInstruction,
    DSLoadB128, SWaitCnt, SBarrier, VXorB32)
from tensilelite.Components.Subtile import mxopt


def cross_tile_lds_prefetch_allocate_weight_half_buffers(self):
    self._mxfp8CrossBRegs=self.vgprPool.checkOutAligned(32,4,tag='mxfp8CrossHalfB')
    self._mxfp8CrossHalfReads={}

def cross_tile_lds_prefetch_reject_missing_interleave(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"cross-tile-lds-prefetch requires native interleaved register weights")
    return True

def cross_tile_lds_prefetch_retain_weight_half_reads(em, self):
    t=self._mxfp8FixedTile
    self.writer._mxfp8CrossHalfReads.setdefault(t,[]).extend(em.instructions)
    if t>0:em.instructions=[]

def cross_tile_lds_prefetch_weight_half_mfma_registers(b, self):
    # Import cycle: kernel writer -> mxopt hooks -> kernel writer.
    from tensilelite.Components.Subtile.Kernel import RegisterTileInfo
    bTile=RegisterTileInfo(self.writer.vgprPool)
    for r in range(8):
        bTile.append(self.writer._mxfp8CrossBRegs+(self._mxfp8FixedTile%2)*16+b*8+r)
    return bTile

def cross_tile_lds_prefetch_weight_half_read_registers(self, tileId):
    # Import cycle: kernel writer -> mxopt hooks -> kernel writer.
    from tensilelite.Components.Subtile.Kernel import RegisterTileInfo
    dstTile=RegisterTileInfo(self.writer.vgprPool)
    for r in range(8):
        dstTile.append(self.writer._mxfp8CrossBRegs+(self._mxfp8FixedTile%2)*16+tileId*8+r)
    return dstTile

def cross_tile_lds_prefetch_release_weight_half_buffers(writer):
    writer.vgprPool.checkIn(writer._mxfp8CrossBRegs)

def cross_tile_lds_prefetch_insert_next_weight_half(body, tile, writer):
    body=cross_tile_lds_prefetch_prefetch_half(body,writer._mxfp8CrossHalfReads[tile+1])
    return body

def cross_tile_lds_prefetch_append_final_weight_half(body, writer):
    for inst in writer._mxfp8CrossHalfReads[mxopt.common.common_k_stages(writer.states.kernel)-1]:
        body.add(inst)

def cross_tile_lds_prefetch_prefetch_half(module,reads):
    """Place the next half's native mapped atoms after its LR base advances."""
    items=list(module.flatitems())
    last=max(i for i,x in enumerate(items) if isinstance(x,(MFMAInstruction,MXMFMAInstruction)))
    items[last:last]=reads
    module.setItems(items);return module



def cross_tile_lds_prefetch_validate_dependencies(printRejectionReason, state):
    """Select the reject missing interleave path."""
    return (mxopt.enabled(
        state,
        'cross-tile-lds-prefetch',
    ) and (not mxopt.enabled(
        state,
        'mfma-lds-interleave',
    ))) and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_reject_missing_interleave(
            printRejectionReason,
            state,
        )


def cross_tile_lds_prefetch_can_weight_half_mfma_registers(subIterK, self):
    """Select the weight half mfma registers path."""
    return getattr(self, '_mxfp8FixedTile', None) is not None and subIterK == 1


def cross_tile_lds_prefetch_can_weight_half_read_registers(tensor, self, placement):
    """Select the weight half read registers path."""
    return tensor == 'B' and getattr(self, '_mxfp8FixedTile', None) is not None and (placement.tiles.subIterK_start == 1)


def cross_tile_lds_prefetch_can_retain_weight_half_reads(self, em):
    """Select the retain weight half reads path."""
    return getattr(self, '_mxfp8FixedTile', None) is not None and em.opType == 'lr' and (em.source.tensor == 'B') and (em.source.tiles.subIterK_start == 1)


def cross_tile_lds_prefetch_n2048_gate(kernel):
    return (mxopt.variant(kernel,'cross-tile-lds-prefetch') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.lds_ring.lds_ring_n2048_fixed_addresses_gate(kernel)
        and mxopt.variant(kernel,'load-spread') == 'n2048-ring'
        and mxopt.variant(kernel,'AIHPBLAS-5999-compact-scales') == 'n2048')


def cross_tile_lds_prefetch_n2048_banks(emitter):
    a=list(emitter.vgprTilesSA[0]);b=[v for group in emitter.vgprTilesSB[:3] for v in group]
    assert len(a)==2 and len(b)==3
    # Native unused scale address registers, plus a dead scale scratch register.
    origin=min(v for group in emitter.vgprTilesB for v in group)
    assert origin in (92,100)
    return [a+b,[v+origin-100 for v in (61,62,63,64,196)]]


def cross_tile_lds_prefetch_n2048_reads(emitter,tile):
    registers=cross_tile_lds_prefetch_n2048_banks(emitter)[tile%2]
    addresses=emitter.writer._mxoptInvariantAddresses;groups=[]
    for half in range(2):
        group=Module('next tile scale read')
        group.add(DSLoadU8(dst=vgpr(registers[half]),src=vgpr(addresses[-2]),ds=DSModifiers(offset=tile*8+half*4)))
        groups.append(group)
    for index in range(3):
        group=Module('next tile scale read')
        group.add(DSLoadB32(dst=vgpr(registers[2+index]),src=vgpr(addresses[-1]),ds=DSModifiers(offset=tile*256+index*5120)))
        groups.append(group)
    return groups


def cross_tile_lds_prefetch_n2048_seed(emitter,module):
    for group in cross_tile_lds_prefetch_n2048_reads(emitter,0):module.add(group)


def cross_tile_lds_prefetch_n2048_extract(emitter,module,tile):
    if mxopt.enabled(emitter.kernel,'byte-scale-reads') and mxopt.byte_scale_reads.byte_scale_reads_n2048_gate(emitter.kernel):
        return
    registers=cross_tile_lds_prefetch_n2048_banks(emitter)[tile%2]
    for register in registers[:2]:
        module.add(VMulU32U24(dst=vgpr(register),src0=0x101,src1=vgpr(register)))


def cross_tile_lds_prefetch_n2048_operands(emitter,state,groups):
    if state['current_tile']%2 == 0:return groups
    old,new=cross_tile_lds_prefetch_n2048_banks(emitter)
    mapping=dict(zip(old,new))
    for group in groups:
        for instruction in group:
            if isinstance(instruction,MXMFMAInstruction):
                instruction.mxsa=vgpr(mapping[instruction.mxsa.regIdx])
                instruction.mxsb=vgpr(mapping[instruction.mxsb.regIdx])
    return groups


def cross_tile_lds_prefetch_mt256_loop(kernel, label, module):
    """Overlap next-tile A0..3 reads with partition-two MFMAs."""
    if not mxopt.common.common_mt256_config(kernel) or not label.startswith('MAINLOOP'):
        return module
    items = list(module.flatitems())
    reads = [x for x in items if isinstance(x,DSLoadB128)
             and x.comment.startswith('A MT=n+1 tile=')]
    addresses = {x.getParams()[1].regIdx for x in reads}
    swaps = [x for x in items if isinstance(x,VXorB32) and x.dst.regIdx in addresses]
    assert len(reads) == 8 and len(swaps) == 2
    # Retain a full global-completion frontier for develop's follower schedule.
    # The coalesced reuse barrier has already retired every current LDS read.
    moved = [SWaitCnt(vlcnt=0,comment='MT256 next activation DMAs available'),
             SBarrier(comment='MT256 next activation publication'),*swaps]
    remove = [*swaps,*reads]
    items = [x for x in items if x not in remove]
    mfmas = [i for i,x in enumerate(items) if isinstance(x,(MFMAInstruction,MXMFMAInstruction))]
    assert len(mfmas) == 64
    # Each of four partitions contains 16 MFMAs in this exact native tile.
    items[mfmas[32]:mfmas[32]] = moved
    out = []; count = 0
    for inst in items:
        out.append(inst)
        if isinstance(inst,(MFMAInstruction,MXMFMAInstruction)):
            if 32 <= count < 40:
                out.append(reads[count-32])
            count += 1
    module.setItems(out)
    return module


def cross_tile_lds_prefetch_is_mt256(kernel):
    """Select this optimization's exact four-wave owner."""
    return (mxopt.variant(kernel, "cross-tile-lds-prefetch") == "mt256"
            and mxopt.common.common_mt256_config(kernel))
