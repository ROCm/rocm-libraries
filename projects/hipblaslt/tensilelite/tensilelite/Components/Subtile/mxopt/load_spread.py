# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Split the refill around local reads and the first four MFMAs."""
from rocisa.code import Module
from rocisa.container import sgpr
from tensilelite.Components.Subtile import mxopt
from rocisa.instruction import SAddU32, SAddCU32, SNop, DSLoadB128, MXMFMAInstruction


def load_spread_mt128_weights(weights):
    # Native GR groups are ordered group, K-half, chunk. Issue K0 for
    # both 16-row groups before LR; K1 follows the first four MFMAs.
    return weights[:2] + weights[4:6], weights[2:4] + weights[6:]


def load_spread_mt128_advance(module, tensor):
    module.add(SAddU32(dst=sgpr('Srd'+tensor),src0=sgpr('Srd'+tensor),src1=4096 if tensor=='A' else 256))
    module.add(SAddCU32(dst=sgpr('Srd'+tensor+'+1'),src0=sgpr('Srd'+tensor+'+1'),src1=0))


def load_spread_mt128_finish(module):
    # Use twelve-cycle refill spacing before the next rendezvous for the exact native owner.
    module.add(SNop(5))
    module.add(SNop(5))


def load_spread_n2048_gate(kernel):
    return (mxopt.variant(kernel,'load-spread') in ('n2048','n2048-ring')
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'copy-issue-order') == 'n2048')


def load_spread_n2048_emit(module, groups, mfmas, kernel):
    """Spread all refill groups against a fixed count of native MFMA slots."""
    if mxopt.variant(kernel,'load-spread') == 'n2048-ring':
        assert mxopt.variant(kernel,'activation-lookahead') == 'n2048'
        return load_spread_n2048_ring_emit(module,groups,mfmas)
    count = len(groups)
    cursor = 0
    for index,instruction in enumerate(mfmas):
        frontier = (index+1)*count//len(mfmas)
        while cursor < frontier:
            module.add(groups[cursor])
            cursor += 1
        module.add(instruction)


def load_spread_n2048_ring_emit(module,groups,mfmas):
    """Issue distant weights early, LDS reads in the middle, and the retired-stage DMA late."""
    weights=[];reads=[];scales=[];activation=[];setup=[];pending=[]
    for group in groups:
        instructions=list(group.flatitems())
        if group.name == 'next wave-local weights':weights.append(group)
        elif group.name == 'next tile scale read':scales.append(group)
        elif any(isinstance(instruction,DSLoadB128) for instruction in instructions):reads.append(group)
        elif group.name == 'prefetched native LDS atom':setup.append(group)
        elif group.name in ('activation stage bases','activation stage WAR barrier'):pending.append(group)
        else:
            atom=Module('scheduled activation request')
            for item in pending:atom.add(item)
            pending=[]
            atom.add(group);activation.append(atom)
    assert not pending
    for group in setup:module.add(group)
    slot=0;positions=[2,3,5,6,8,10,11,13]
    for instruction in mfmas:
        if isinstance(instruction,MXMFMAInstruction):
            for index,group in enumerate(weights):
                if positions[index] == slot:module.add(group)
            for index,group in enumerate(scales):
                if [1,1,2,2,3][index] == slot:module.add(group)
            for index,group in enumerate(reads):
                if 3+(index+1)//2 == slot:module.add(group)
            for index,group in enumerate(activation):
                if [15,16,18,20,21,23][index] == slot:module.add(group)
            slot+=1
        module.add(instruction)
    assert slot == 24,slot
