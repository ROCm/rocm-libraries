# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native activation-lookahead emission hooks."""
from rocisa.container import sgpr
from rocisa.instruction import SMovB32, SAddU32, SAddCU32

from rocisa.code import Module
from rocisa.instruction import BufferLoadB128
from tensilelite.Components.Subtile import mxopt
from tensilelite.Components.Subtile.LogicalScheduler import GRIncOp, MFMATileRange, GRPlacement

from .lds_ring import lds_ring_mt128_native_gr



def activation_lookahead_reject_missing_scale_ring(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"activation-lookahead requires the exact native scale-preload ring")
    return True

def activation_lookahead_advance_activation_stage(em, tile, kernel):
    tile += 4 if mxopt.common.common_has_eight_stage_schedule(kernel) else 1
    if tile >= mxopt.common.common_k_stages(kernel):
        em.instructions = []
    return tile

def activation_lookahead_load_third_activation_stage(module, self, writer):
    emitter=self._emitter
    emitter._mxfp8WholeK=True
    for inst in emitter.emit_gr_inc(GRIncOp(tensor='B')):
        module.add(inst)
    emitter._mxfp8WholeK=False
    emitter._mxfp8BSeedStage=2
    for gr in self._make_gr_all_tensors(2, {'A': MFMATileRange(0,self.config.numSubIterK,0,self.config.numMFMATilesM), 'B': MFMATileRange(0,self.config.numSubIterK,0,self.config.numMFMATilesN)}):
        if isinstance(gr,GRPlacement) and gr.tensor=='B':
            insts=emitter.emit_gr(gr)
            for inst in insts:
                module.add(inst)
            writer._mxfp8Issued.extend(('B',2,gr.tiles.subIterK_start) for i in insts if isinstance(i,BufferLoadB128))
    emitter._mxfp8BSeedStage=None


def activation_lookahead_build_activation_seed(self, writer, kernel, record=False):
    module=Module('native third activation stage before preloop frontier')
    emitter=self._emitter
    for tile in range(2,6 if mxopt.common.common_has_eight_stage_schedule(kernel) else 3):
        emitter._mxfp8WholeK=True
        for inst in emitter.emit_gr_inc(GRIncOp(tensor='B')):
            module.add(inst)
        emitter._mxfp8WholeK=False
        emitter._mxfp8BSeedStage=tile
        for gr in self._make_gr_all_tensors(tile, {
                'A': MFMATileRange(0,self.config.numSubIterK,0,self.config.numMFMATilesM),
                'B': MFMATileRange(0,self.config.numSubIterK,0,self.config.numMFMATilesN)}):
            if isinstance(gr,GRPlacement) and gr.tensor=='B':
                for inst in emitter.emit_gr(gr):
                    module.add(inst)
                    if record and isinstance(inst,BufferLoadB128):
                        writer._mxfp8Requests[id(inst)]=(inst,('B',tile,gr.tiles.subIterK_start))
        emitter._mxfp8BSeedStage=None
    if mxopt.enabled(kernel, 'prefetch-lookahead'):
        mxopt.prefetch_lookahead.prefetch_lookahead_fill_final_weight_window(kernel, module, writer)
    return module


def activation_lookahead_validate_dependencies(printRejectionReason, state):
    """Select the reject missing scale ring path."""
    return (mxopt.enabled(
        state,
        'activation-lookahead',
    ) and (not mxopt.enabled(
        state,
        'scale-preload',
    ))) and mxopt.activation_lookahead.activation_lookahead_reject_missing_scale_ring(
            printRejectionReason,
            state,
        )


def activation_lookahead_advance_activation_stage_applies(role, fixed):
    """Select advance activation stage for this schedule."""
    return role == 'B' and fixed is not None


def activation_lookahead_load_third_activation_stage_applies(kernel):
    """Select load third activation stage for this schedule."""
    return not mxopt.enabled(kernel, 'preshuffle-to-registers')



def activation_lookahead_mt128_config(state):
    state.update(activation_distance=5, activation_origin=0, activation_stride=8192, activation_stages=6)


def activation_lookahead_mt128_seed(scheduler, writer, kernel, module, state):
    state['tensor_filter'] = {'B'}
    for tile in range(2,5):
        state['issue_activation_tile'] = tile
        module.add(SMovB32(dst=sgpr(state['writeB']),src=tile*8192))
        for group in lds_ring_mt128_native_gr(scheduler,writer,kernel,state):
            for instruction in group:
                module.add(instruction)
        module.add(SAddU32(dst=sgpr('SrdB'),src0=sgpr('SrdB'),src1=256))
        module.add(SAddCU32(dst=sgpr('SrdB+1'),src0=sgpr('SrdB+1'),src1=0))
    del state['tensor_filter']
    del state['issue_activation_tile']


def activation_lookahead_mt128_stage(state, tile):
    return state.get('activation_origin',98304)+tile%state.get('activation_stages',4)*state.get('activation_stride',16384)


def activation_lookahead_n512_gate(kernel):
    return (mxopt.variant(kernel, 'activation-lookahead') == 'n512'
        and mxopt.enabled(kernel, 'scale-preload')
        and mxopt.lds_ring.lds_ring_n512_gate(kernel))


def activation_lookahead_n512_config(kernel, config):
    if activation_lookahead_n512_gate(kernel):
        config.update(activation_stages=11, activation_distance=11)


def activation_lookahead_n2048_gate(kernel):
    return (mxopt.variant(kernel,'activation-lookahead') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'decoupled-weight-waits') == 'n2048'
        and mxopt.variant(kernel,'lds-ring') == 'n2048')


def activation_lookahead_n2048_frontier(kernel,tile):
    # Early activation leaves a contiguous future weight tail; reordered copies leave both tails.
    if tile == 0:return 12
    if not mxopt.enabled(kernel,"copy-issue-order"):
        return 14 if tile < 17 else 8 if tile < 19 else 0
    return 20 if tile < 17 else 14 if tile == 17 else 8 if tile == 18 else 0
