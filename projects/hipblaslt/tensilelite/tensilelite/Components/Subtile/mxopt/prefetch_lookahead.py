# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native prefetch-lookahead emission hooks."""
from rocisa.code import Module
from rocisa.instruction import SAddU32, SAddCU32, BufferLoadB128, SWaitCnt, VAddU32

from rocisa.container import MUBUFModifiers, sgpr, vgpr
from tensilelite.Components.Subtile import mxopt

from .preshuffle_to_registers import preshuffle_to_registers_mt128_gr

def prefetch_lookahead_reject_missing_entry_fill(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"prefetch-lookahead requires entry-fill")
    return True

def prefetch_lookahead_wait_for_early_weights(module):
    module.add(SWaitCnt(kmcnt=0,comment="two early weights; fill remaining window after args"))


def prefetch_lookahead_fill_interleaved_weight_tiles(kernel, m, st, tile, writer):
    if mxopt.common.common_has_eight_stage_schedule(kernel):
        tiles = [2,3] if tile==-1 else []
    elif mxopt.common.common_has_n128_output(kernel):
        tiles = []
    elif mxopt.common.common_has_double_n32_grid(kernel):
        tiles = [tile+2]
    else:
        tiles = [] if tile==0 else [2,3]
    for t in tiles:
        m.add(mxopt.preshuffle_to_registers.preshuffle_to_registers_load_remaining_entry_weights(writer,kernel,t,st.idx))

def prefetch_lookahead_fill_final_weight_window(kernel, module, writer):
    with writer.allocTmpSgpr(5,alignment=4,tag="mxfp8FinalWindowWeight") as st:
        if mxopt.common.common_has_eight_stage_schedule(kernel):
            module.add(mxopt.preshuffle_to_registers.preshuffle_to_registers_load_remaining_entry_weights(writer,kernel,4,st.idx,initialize=True,record=False))
            module.add(VAddU32(dst=vgpr(writer._mxfp8WindowAddress), src0=8192, src1=vgpr(writer._mxfp8WindowAddress)))
        elif mxopt.common.common_has_n128_output(kernel):
            module.add(mxopt.preshuffle_to_registers.preshuffle_to_registers_load_remaining_entry_weights(writer,kernel,3,st.idx,initialize=True,record=False))
            module.add(mxopt.preshuffle_to_registers.preshuffle_to_registers_load_remaining_entry_weights(writer,kernel,4,st.idx,record=False))
        else:module.add(mxopt.preshuffle_to_registers.preshuffle_to_registers_load_remaining_entry_weights(writer,kernel,4,st.idx,initialize=True,record=False))



def prefetch_lookahead_validate_dependencies(printRejectionReason, state):
    if mxopt.variant(state, "prefetch-lookahead") in {"mt128", "n512", "splitk128", "n2048"}:
        return False
    """Select the reject missing entry fill path."""
    return (mxopt.enabled(
        state,
        'prefetch-lookahead',
    ) and (not mxopt.enabled(
        state,
        'entry-fill',
    ))) and mxopt.prefetch_lookahead.prefetch_lookahead_reject_missing_entry_fill(
            printRejectionReason,
            state,
        )


def prefetch_lookahead_can_skip_weight_pointer_updates(tensor, self):
    """Select the emit gr inc path."""
    return tensor == 'A' and not mxopt.common.common_has_eight_stage_schedule(self.kernel) and getattr(self, '_mxfp8FixedTile', None) is not None


def prefetch_lookahead_wait_for_early_weights_applies(t, kernel):
    """Select wait for early weights for this schedule."""
    return t == 2 and mxopt.common.common_has_n32_output(kernel)


def prefetch_lookahead_weight_stage(kernel, fixed, native_stage):
    """Reuse a consumed tile four stages before the weight is needed."""
    return native_stage + 2 if mxopt.common.common_has_eight_stage_schedule(kernel) and fixed is not None else native_stage


def prefetch_lookahead_load_rolling_weights(writer, kernel, placement, fixed):
    tile = prefetch_lookahead_weight_stage(kernel, fixed, fixed + placement.mtIteration)
    if tile < 5 or tile >= 8 or placement.tiles.subIterK_start:
        return []
    return [BufferLoadB128(
        dst=vgpr(writer._mxfp8WeightRegs+(tile%5)*16+i*4,4),
        vaddr=vgpr(writer._mxfp8WindowAddress), saddr=sgpr('SrdA',4), soffset=0,
        mubuf=MUBUFModifiers(offen=True,nt=True,offset12=i*1024),
    ) for i in range(4)]


def prefetch_lookahead_can_front_weight_tiles(kernel):
    return mxopt.common.common_has_eight_stage_schedule(kernel)


def prefetch_lookahead_mt128_config(state):
    state.update(weight_distance=3, weight_banks=4)


def prefetch_lookahead_mt128_seed(writer, module, state):
    state['issue_tile'] = 2
    for group in ([] if mxopt.enabled(writer.states.kernel, 'prologue-trim') else preshuffle_to_registers_mt128_gr(state)):
        for instruction in group:
            module.add(instruction)
    if not mxopt.enabled(writer.states.kernel, 'prologue-trim'):
        state['requests'].extend([('A', 2)]*8)
    module.add(SAddU32(dst=sgpr('SrdA'), src0=sgpr('SrdA'), src1=4096))
    module.add(SAddCU32(dst=sgpr('SrdA+1'), src0=sgpr('SrdA+1'), src1=0))



def prefetch_lookahead_n512_config(kernel, config):
    """Four weight banks with distance three; activation ownership is unchanged."""
    if mxopt.variant(kernel, 'prefetch-lookahead') == 'n512':
        config.update(weight_banks=4, weight_distance=3)


def prefetch_lookahead_splitk128_distance():
    """Admit two tiles in the native three-stage split-K ring."""
    return 2
def prefetch_lookahead_n2048_config(state):
    """Two complete weight K tiles ahead, with three cyclic banks."""
    if mxopt.variant(state['emitter'].kernel, 'prefetch-lookahead') == 'n2048':
        state.update(weight_distance=2, weight_banks=3)


def prefetch_lookahead_n2048_frontier(kernel, tile):
    """Leave the next complete weight tile outstanding at publication.

    Copy issue order places activation requests last, so its publication must
    drain all requests instead of retaining the eight newer weight requests.
    """
    return (8 if mxopt.variant(kernel, 'prefetch-lookahead') == 'n2048'
            and 0 < tile < 19 and not mxopt.enabled(kernel, 'copy-issue-order')
            else 0)


def prefetch_lookahead_n2048_activation_gate(kernel):
    """Order rolling scales ahead of B while retaining two future W tiles."""
    return (mxopt.variant(kernel, 'prefetch-lookahead') == 'n2048'
            and mxopt.common.common_has_n2048_tile(kernel)
            and not mxopt.enabled(kernel, 'scale-preload'))


def prefetch_lookahead_n2048_activation_groups(groups):
    """Retire rolling scales first; issue each native B DMA independently.

    The native emitter returns B, SA and SB modules. B contains six requests;
    scheduling that module as one request delays the older scale requests at
    the eight-request weight frontier. Scale preload removes those rolling
    requests and retains the separately measured faster B burst schedule.
    """
    assert len(groups) == 3
    requests = []
    atom = Module('native activation request')
    for instruction in groups[0].flatitems():
        atom.add(instruction)
        if isinstance(instruction, BufferLoadB128):
            requests.append(atom)
            atom = Module('native activation request')
    assert len(requests) == 6
    for instruction in atom.flatitems():
        requests[-1].add(instruction)
    return groups[1:] + requests
