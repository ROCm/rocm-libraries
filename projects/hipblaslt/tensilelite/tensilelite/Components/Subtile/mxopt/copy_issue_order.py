# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Issue register weights ahead of LR, then refill the activation LDS stage."""
from rocisa.code import Module
from tensilelite.Components.Subtile import mxopt
from rocisa.instruction import SWaitCnt, SBarrier, SNop

from .lds_ring import (lds_ring_mt128_frontier, lds_ring_mt128_native_gr,
    lds_ring_mt128_native_lr, lds_ring_mt128_refill_advance, lds_ring_mt128_advance)
from .preshuffle_to_registers import preshuffle_to_registers_mt128_mfmas
from .aihpblas_5999_compact_scales import aihpblas_5999_compact_scales_mt128_extract

def copy_issue_order_mt128_body(scheduler,writer,kernel,state,refill):
    module=Module('copy-issue-order native body')
    module.add(SWaitCnt(vlcnt=lds_ring_mt128_frontier(state,('B',))))
    module.add(SBarrier(comment='copy-issue-order: activation ready across waves'))
    before=len(state['requests'])
    groups=lds_ring_mt128_native_gr(scheduler,writer,kernel,state) if refill else []
    requests=state['requests'][before:]
    del state['requests'][before:]
    # With both scale panels hoisted, each group owns exactly one A/B load.
    assert len(groups)==len(requests),(len(groups),len(requests))
    weights=[(group,request) for group,request in zip(groups,requests) if request[0]=='A']
    activation=[(group,request) for group,request in zip(groups,requests) if request[0]=='B']
    def issue(selected):
        for group,request in selected:
            for instruction in group:
                module.add(instruction)
            state['requests'].append(request)
    late=[]
    if mxopt.enabled(kernel,'load-spread'):
        weights,late=mxopt.load_spread.load_spread_mt128_weights(weights)
    issue(weights)
    module.add(lds_ring_mt128_native_lr(scheduler,writer,kernel,state))
    issue(activation)
    if mxopt.enabled(kernel,'load-spread') and activation:
        mxopt.load_spread.load_spread_mt128_advance(module,'B')
    module.add(SWaitCnt(vlcnt=lds_ring_mt128_frontier(state,('A',))))
    mfmas=preshuffle_to_registers_mt128_mfmas(scheduler,state)
    for half in (0,1):
        module.add(SWaitCnt(dscnt=4 if half==0 else 0))
        if half==1:
            issue(late)
            if mxopt.enabled(kernel,'load-spread') and weights+late:
                mxopt.load_spread.load_spread_mt128_advance(module,'A')
        if half==0:
            aihpblas_5999_compact_scales_mt128_extract(module,state)
        for instruction in mfmas[half]:
            module.add(instruction)
    if mxopt.enabled(kernel,'load-spread') and state.get('unrolled',False):
        mxopt.load_spread.load_spread_mt128_finish(module)
    if refill and not mxopt.enabled(kernel,'load-spread'):
        lds_ring_mt128_refill_advance(writer,module,state)
    if not state.get('unrolled',False):
        lds_ring_mt128_advance(module,state['readA'],32768,98304,0)
        lds_ring_mt128_advance(module,state['readB'],state['activation_stride'],state['activation_origin']+state['activation_stages']*state['activation_stride'],state['activation_origin'])
        module.add(SNop(7));module.add(SNop(7))
    return module



def copy_issue_order_mt16_body(module,kernel,tile,weights,activation,requests):
    # Replace the native one-group-ahead PLR and eight-slot global-read spread.
    for group in range(8):
        mxopt.common.common_mt16_local_read(module,tile,group,True)
    mxopt.common.common_mt16_scales(module,tile,kernel)
    for request in activation:
        module.add(request)
        requests.append(('B',tile+2))
    for group in range(8):
        mxopt.common.common_mt16_mfma(module,tile,group,True)
    for request in weights:
        module.add(request)
        requests.append(('W',tile+2))

def copy_issue_order_n512_front_weights(kernel, separate):
    return separate and mxopt.enabled(kernel,'copy-issue-order')



def copy_issue_order_n2048_gate(kernel):
    return (mxopt.variant(kernel,'copy-issue-order') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'prefetch-lookahead') == 'n2048'
        and mxopt.variant(kernel,'scale-preload') == 'n2048')


def copy_issue_order_n2048_groups(kernel, groups, weight_count):
    # Publish the next cross-wave tile before issuing the more distant weights.
    return groups[weight_count:]+groups[:weight_count] if copy_issue_order_n2048_gate(kernel) else groups


def copy_issue_order_n2048_frontier(kernel, tile):
    # The eight newest requests belong to weights for the next K tile.
    return 8 if copy_issue_order_n2048_gate(kernel) and 0 < tile < 19 else 0


def copy_issue_order_n2048_slots():
    return [1,2,4,6,7,9,11,13],[14,16,18,19,21,23]
