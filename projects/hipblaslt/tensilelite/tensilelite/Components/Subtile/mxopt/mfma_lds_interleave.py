# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native mfma-lds-interleave emission hooks."""

from rocisa.code import Label
from rocisa.container import RegisterContainer
from rocisa.instruction import SBarrier, SWaitCnt, MUBUFReadInstruction, Instruction, DSLoadB32, DSLoadB64, DSLoadB128, MFMAInstruction, MXMFMAInstruction
from tensilelite.Components.Subtile import mxopt


def mfma_lds_interleave_reject_missing_register_weights(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"mfma-lds-interleave requires native register weights")
    return True

def mfma_lds_interleave_relax_operand_waits(kernel, module):
    module=mfma_lds_interleave_partial_waits(module,includeMfmaOperands=mxopt.common.common_uses_two_wave_layout(kernel))
    return module

def mfma_lds_interleave_regs(arg):
    if not isinstance(arg,RegisterContainer) or arg.regType!='v' or not isinstance(arg.regIdx,int):return set()
    return set(range(arg.regIdx,arg.regIdx+arg.regNum))

def mfma_lds_interleave_reads(inst):
    if not isinstance(inst,Instruction):return set()
    return set().union(*(mfma_lds_interleave_regs(r) for r in inst.getParams()[1:]))

def mfma_lds_interleave_partial_waits(module, includeMfmaOperands=False):
    items=list(module.flatitems());queue=[];out=[]
    for i,inst in enumerate(items):
        if isinstance(inst,Label):queue=[]
        if isinstance(inst,(DSLoadB32,DSLoadB64,DSLoadB128)):
            queue.append(mfma_lds_interleave_regs(inst.dst))
        if isinstance(inst,SWaitCnt) and inst.dscnt==0:
            use=set()
            for nxt in items[i+1:]:
                if isinstance(nxt,Label):break
                use |= mfma_lds_interleave_reads(nxt)&set().union(*queue) if queue else set()
                # Scale extraction precedes MFMA. Its first SA read is not a
                # completion frontier for the other SA word and the SB operand.
                if includeMfmaOperands:
                    if isinstance(nxt,(MFMAInstruction,MXMFMAInstruction)):break
                    if isinstance(nxt,(DSLoadB32,DSLoadB64,DSLoadB128,SWaitCnt)):break
                elif use:break
            last=max((j for j,r in enumerate(queue) if r&use),default=-1)
            if last>=0:
                cnt=min(15,len(queue)-last-1)
                inst=SWaitCnt(dscnt=cnt,vlcnt=inst.vlcnt,vscnt=inst.vscnt,kmcnt=inst.kmcnt,comment='native current operand LDS completion')
                queue=queue[last+1:]
            else:queue=[]
        out.append(inst)
    module.setItems(out);return module



def mfma_lds_interleave_validate_dependencies(printRejectionReason, state):
    """Select the reject missing register weights path."""
    return (mxopt.enabled(
        state,
        'mfma-lds-interleave',
    ) and (not mxopt.enabled(
        state,
        'preshuffle-to-registers',
    ))) and mxopt.mfma_lds_interleave.mfma_lds_interleave_reject_missing_register_weights(
            printRejectionReason,
            state,
        )


def mfma_lds_interleave_mt256_loop(kernel, label, module, scheduler):
    """Schedule scale LDS reads first and wait at each actual MFMA consumer."""
    if not mxopt.common.common_mt256_config(kernel):
        return module
    items = list(module.flatitems())
    data_reads = [x for x in items if isinstance(x, DSLoadB128)]
    if label == 'PRELOOP':
        scheduler._mxoptMt256Pending = [mfma_lds_interleave_regs(x.dst) for x in data_reads[-16:]]
        return module
    if not label.startswith('MAINLOOP'):
        return module
    first = next(i for i,x in enumerate(items) if isinstance(x, DSLoadB128))
    scales = [x for x in items if isinstance(x, DSLoadB32)
              and "refresh next C0" not in x.comment]
    # Scale atoms retain their original address and order; only issue moves.
    items = [x for x in items if x not in scales]
    items[first:first] = scales
    pending = list(scheduler._mxoptMt256Pending)
    out = []
    for i,inst in enumerate(items):
        if isinstance(inst, (DSLoadB32,DSLoadB64,DSLoadB128)):
            pending.append(mfma_lds_interleave_regs(inst.dst))
        if isinstance(inst, SWaitCnt) and inst.dscnt >= 0:
            frontier = next((x for x in items[i+1:] if isinstance(x, (SBarrier, DSLoadB32, DSLoadB64, DSLoadB128, MUBUFReadInstruction))), None)
            if isinstance(frontier, SBarrier):
                pending = []
            else:
                # Preserve any independent global/store/scalar completion.
                if any(x >= 0 for x in (inst.vlcnt,inst.vscnt,inst.kmcnt)):
                    out.append(SWaitCnt(vlcnt=inst.vlcnt,vscnt=inst.vscnt,kmcnt=inst.kmcnt))
                continue
        if isinstance(inst,(MFMAInstruction,MXMFMAInstruction)):
            needed = mfma_lds_interleave_reads(inst)
            last = max((j for j,r in enumerate(pending) if r & needed),default=-1)
            if last >= 0:
                count = 0 if mxopt.enabled(kernel, "coalesced-lds-reuse") else min(15,len(pending)-last-1)
                out.append(SWaitCnt(dscnt=count,comment='MT256 current MFMA operand completion'))
                pending = pending[-count:] if count else []
        out.append(inst)
    scheduler._mxoptMt256Pending = pending
    module.setItems(out)
    return module


def mfma_lds_interleave_is_mt256(kernel):
    """Select this optimization's exact four-wave owner."""
    return (mxopt.variant(kernel, "mfma-lds-interleave") == "mt256"
            and mxopt.common.common_mt256_config(kernel))
