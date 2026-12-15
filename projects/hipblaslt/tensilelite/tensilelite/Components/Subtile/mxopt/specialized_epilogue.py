# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native specialized-epilogue emission hooks."""

from rocisa.container import vgpr
from rocisa.instruction import SAddCU32, SAddU32, SEndpgm, SLShiftLeftB32, VAddU32, VAndB32, VBfeU32, VLShiftLeftAddU32, VLShiftLeftB32, VLShiftRightB32, VMulLOU32
from rocisa.code import Module
from rocisa.container import sgpr
from rocisa.instruction import SMovB32, SMovB64
from .common import common_guarded_store
from tensilelite.Components.Subtile import mxopt


def specialized_epilogue_retain_early_load_flag(keptSgprs):
    keptSgprs.append("Mxfp8EarlyA")

def specialized_epilogue_zero_store_batch_origin(kernel, module, self, srdTcList):
    module=specialized_epilogue_zero_batch(self,kernel,module,srdTcList)
    return module

def specialized_epilogue_zero_store_batch_origin_copy(kernel, module, self, srdTcList):
    module=specialized_epilogue_zero_batch(self,kernel,module,srdTcList)
    return module

def specialized_epilogue_replace_store_coordinates(kernel, module, self):
    return specialized_epilogue_store_coordinates(self,kernel,module)

def specialized_epilogue_remove_unused_fused_arguments(_epMod, self):
    _epMod=specialized_epilogue_unused_fused_args(self,_epMod)
    return _epMod

def specialized_epilogue_initialize_regular_store_srd(ch, module, self):
    module=specialized_epilogue_regular_srd(self,module,ch)
    return module

def specialized_epilogue_reject_incompatible_epilogue(printRejectionReason, state):
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    reject(state,printRejectionReason,"specialized-epilogue requires native aligned-scale one-wave chain and activation none")
    return True

def specialized_epilogue_finish_fixed_store_owner(module):
    module.add(SEndpgm(comment="native fixed owner exhausted after fused store"))


def specialized_epilogue_regular_srd(writer,normal,ch):
    if ch not in ('C','D'):return normal
    exact=Module('Mxfp8 regular generated SRD')
    exact.add(SMovB64(dst=sgpr('Srd'+ch,2),src=sgpr('Address'+ch,2)))
    exact.add(SMovB32(dst=sgpr('Srd'+ch+'+2'),src='BufferOOB'))
    exact.add(SMovB32(dst=sgpr('Srd'+ch+'+3'),src='Srd127_96'))
    exact.add(writer.shiftSrd(ch))
    return common_guarded_store(writer,normal,exact)

def specialized_epilogue_zero_batch(writer,kernel,normal,channels):
    if any(ch not in ('C','D') for ch in channels):return normal
    # WG1=WG2=0 and a whole-K static owner: regular SRDs already point at
    # the matrix base; native per-lane/orphan vaddr still supplies WG0.
    exact=Module('Mxfp8 zero batch store origin')
    if mxopt.common.common_has_n128_output(kernel):
        with writer.allocTmpSgpr(1,tag='mxfp8TokenStoreOrigin') as st:
            exact.add(SLShiftLeftB32(dst=sgpr(st.idx),src=sgpr('WorkGroup1'),shiftHex=19))
            for ch in channels:
                exact.add(SAddU32(dst=sgpr('Srd'+ch),src0=sgpr('Srd'+ch),src1=sgpr(st.idx)))
                exact.add(SAddCU32(dst=sgpr('Srd'+ch+'+1'),src0=sgpr('Srd'+ch+'+1'),src1=0))
    return common_guarded_store(writer,normal,exact)

def specialized_epilogue_unused_fused_args(writer,normal):
    # This is called only inside the native fused arm: its existing predicate
    # also proves alpha1/beta0/null optional pointers. Allocations stay native.
    return common_guarded_store(writer,normal,Module('Mxfp8 unused native fused epilogue loads'))

def specialized_epilogue_store_coordinates(writer,kernel,normal):
    """Exact one-wave coordinate atoms using the native store's allocations."""
    if not getattr(writer,"_mxfp8FixedStoreOwner",False):return normal
    exact=Module('Mxfp8 exact native store coordinates')
    n128=mxopt.common.common_has_n128_output(kernel)
    assert (kernel['NumThreads']==64 and kernel['MacroTile0']==16 or (mxopt.common.common_uses_two_wave_layout(kernel)) and kernel['NumThreads']==128 and kernel['MacroTile0']==32) and kernel['MacroTile1']==(64 if n128 else 32)
    row,col=writer.vgprs.coord0,writer.vgprs.coord1
    exact.add(VAndB32(dst=vgpr(col),src0=15,src1=vgpr('Serial')))
    if not writer.states.postLoopStoreInNll:
        exact.add(VMulLOU32(dst=vgpr(writer.vgprs.cinRowPtr),src0=vgpr(col),src1=sgpr('StrideC1J')))
    if mxopt.common.common_has_eight_stage_schedule(kernel):
        exact.add(VMulLOU32(dst=vgpr(writer.vgprs.coutRowPtrD),src0=sgpr("StrideD1J"),src1=vgpr(col)))
    else:
        exact.add(VLShiftLeftB32(dst=vgpr(writer.vgprs.coutRowPtrD),shiftHex=13 if mxopt.common.common_has_double_n32_grid(kernel) else 12,src=vgpr(col)))
    exact.add(VLShiftRightB32(dst=vgpr(row),shiftHex=4,src=vgpr('Serial')))
    if mxopt.common.common_uses_two_wave_layout(kernel):
        wave=writer.vgprPool.checkOut(1,tag='mxfp8StoreWave')
        exact.add(VBfeU32(dst=vgpr(row),src0=vgpr('Serial'),src1=4,src2=2))
        exact.add(VLShiftRightB32(dst=vgpr(wave),shiftHex=6,src=vgpr('Serial')))
        exact.add(VLShiftLeftAddU32(dst=vgpr(row),src0=vgpr(wave),shiftHex=2,src1=vgpr(row)))
        writer.vgprPool.checkIn(wave)
    exact.add(VLShiftLeftB32(dst=vgpr(row),shiftHex=2,src=vgpr(row)))
    with writer.allocTmpSgpr(1,tag='mxfp8ExactStoreWG') as st:
        exact.add(SLShiftLeftB32(dst=sgpr(st.idx),shiftHex=5 if mxopt.common.common_uses_two_wave_layout(kernel) else 4,src=sgpr('WorkGroup0')))
        exact.add(VAddU32(dst=vgpr(row),src0=sgpr(st.idx),src1=vgpr(row)))
    if n128:
        with writer.allocTmpSgpr(1,tag='mxfp8N128StoreTokenWG') as st:
            exact.add(SLShiftLeftB32(dst=sgpr(st.idx),src=sgpr('WorkGroup1'),shiftHex=6))
            exact.add(VAddU32(dst=vgpr(col),src0=sgpr(st.idx),src1=vgpr(col)))
    return exact





def specialized_epilogue_validate_dependencies(printRejectionReason, state):
    """Select the reject incompatible epilogue path."""
    return (mxopt.enabled(
        state,
        'specialized-epilogue',
    ) and (not (mxopt.enabled(
        state,
        'aligned-scale-reads',
    ) and state['ProblemType']['ActivationType'] == 'none'))) and mxopt.specialized_epilogue.specialized_epilogue_reject_incompatible_epilogue(
            printRejectionReason,
            state,
        )


def specialized_epilogue_can_finish_fixed_store_owner(writer):
    """Select the finish fixed store owner path."""
    return getattr(writer, '_mxfp8FixedStoreOwner', False)


def specialized_epilogue_finish_store_path(module, plain_label, plain, done_label):
    specialized_epilogue_finish_fixed_store_owner(module)
    module.add(plain_label)
    module.add(plain)
    module.add(done_label)
    return module


def specialized_epilogue_can_build_subtile_fused_store(pgr, kernel, self):
    if mxopt.variant(kernel, "epilogue-trim") == "mt128":
        return pgr >= 2
    """Select the build subtile fused store path."""
    return pgr >= 2 and (not (mxopt.enabled(
        kernel,
        'epilogue-trim',
    ) or (mxopt.enabled(
        kernel,
        'specialized-epilogue',
    ) and getattr(self, '_mxfp8FixedStoreOwner', False))))


def specialized_epilogue_mt256_fused_arguments(kernel, normal):
    # Native fused eligibility already requires null beta/bias/scalar scales.
    # Keep its stores and allocations, omitting only unused argument setup.
    if mxopt.common.common_mt256_config(kernel):
        return Module('MT256 unused fused epilogue arguments')
    return normal


def specialized_epilogue_is_mt256(kernel):
    """Select this optimization's exact four-wave owner."""
    return (mxopt.variant(kernel, "specialized-epilogue") == "mt256"
            and mxopt.common.common_mt256_config(kernel))
