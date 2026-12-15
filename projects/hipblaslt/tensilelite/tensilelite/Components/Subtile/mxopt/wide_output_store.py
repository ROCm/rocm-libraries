# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native wide-output-store emission hooks."""

from rocisa.instruction import SMovB32, SMulI32, SAddU32, VMulLOU32, SLShiftLeftB32, SSubBU32, SSubU32, VBfeU32, VLShiftLeftAddU32, VCvtPkF32toBF16, VPermlane16SwapB32, VAndB32, VLShiftLeftB32, VLShiftRightB32, VAddU32, SMovB64, SNop, BufferStoreB128
from tensilelite.Components.Subtile import mxopt
from rocisa.code import Module
from rocisa.container import vgpr, sgpr, MUBUFModifiers


def wide_output_store_reject_incompatible_store(printRejectionReason, state):
    if wide_output_store_n2048_config(state):
        return False
    # Import cycle: Solution -> mxopt.common -> Solution.
    from tensilelite.SolutionStructs.Solution import reject
    if not (mxopt.common.common_has_n128_output(state) and mxopt.enabled(state, "epilogue-trim")):
      reject(state,printRejectionReason,"wide-output-store requires exact N128 epilogue trim")
      return True
    return False

def wide_output_store_store_adjacent_token_rows(blockIdxN, globalOffset, isGlc, isNT, isSlc, module, self, tmpInrSgpr, vc):
    module.add(mxopt.wide_output_store.wide_output_store_build_wide_orphan_store(
                   self,
                   [vc(i) for i in range(4)],
                   globalOffset,
                   blockIdxN,
                   isGlc,
                   isSlc,
                   isNT,
               ))
    self._epilogScratchFree(tmpInrSgpr)
    return module


def wide_output_store_build_wide_orphan_store(self,sources,globalOffset,blockN,isGlc,isSlc,isNT):
  """Native adjacent token-subtile packing; retain the fused NLL store owner."""
  m=Module("Mxfp8 native wide orphan store")
  writer=self.parentWriter
  if blockN==0:
    assert not hasattr(writer,"_mxfp8WidePack")
    writer._mxfp8WidePack=writer.vgprPool.checkOutAligned(6,4,tag="mxfp8WideOrphanPack")
  pack=writer._mxfp8WidePack
  off=2 if blockN%2 else 0
  m.add(VCvtPkF32toBF16(dst=vgpr(pack+off),src0=sources[0],src1=sources[1]))
  m.add(VCvtPkF32toBF16(dst=vgpr(pack+off+1),src0=sources[2],src1=sources[3]))
  if blockN%2==0:return m
  m.add(VPermlane16SwapB32(dst=vgpr(pack),src=vgpr(pack+2)))
  m.add(VPermlane16SwapB32(dst=vgpr(pack+1),src=vgpr(pack+3)))
  addr=pack+4;tmp=pack+5
  if blockN==1:
    # Two adjacent token subtiles share one address across both wide stores.
    m.add(VAndB32(dst=vgpr(addr),src0=15,src1=vgpr("Serial")))
    m.add(VLShiftLeftB32(dst=vgpr(addr),shiftHex=13,src=vgpr(addr)))
    m.add(VBfeU32(dst=vgpr(tmp),src0=vgpr("Serial"),src1=4,src2=1))
    m.add(VLShiftLeftAddU32(dst=vgpr(addr),src0=vgpr(tmp),shiftHex=17,src1=vgpr(addr)))
    m.add(VBfeU32(dst=vgpr(tmp),src0=vgpr("Serial"),src1=5,src2=1))
    m.add(VLShiftLeftAddU32(dst=vgpr(addr),src0=vgpr(tmp),shiftHex=4,src1=vgpr(addr)))
    m.add(VLShiftRightB32(dst=vgpr(tmp),shiftHex=6,src=vgpr("Serial")))
    m.add(VLShiftLeftAddU32(dst=vgpr(addr),src0=vgpr(tmp),shiftHex=5,src1=vgpr(addr)))
    with writer.allocTmpSgpr(1,tag="mxfp8WideFeatureWG") as st:
      m.add(SLShiftLeftB32(dst=sgpr(st.idx),src=sgpr("WorkGroup0"),shiftHex=6))
      m.add(VAddU32(dst=vgpr(addr),src0=sgpr(st.idx),src1=vgpr(addr)))
  with writer.allocTmpSgpr(4,alignment=4,tag="mxfp8WideOrphanSrd") as st:
    m.add(SMovB64(dst=sgpr(st.idx,2),src=sgpr("SrdD",2)))
    m.add(SMovB64(dst=sgpr(st.idx+2,2),src=sgpr("SrdD+2",2)))
    m.add(SSubU32(dst=sgpr(st.idx),src0=sgpr(st.idx),src1=131072))
    m.add(SSubBU32(dst=sgpr(st.idx+1),src0=sgpr(st.idx+1),src1=0))
    m.add(SNop(0))
    m.add(BufferStoreB128(src=vgpr(pack,4),vaddr=vgpr(addr),saddr=sgpr(st.idx,4),soffset=0,mubuf=MUBUFModifiers(offen=True,offset12=globalOffset,glc=isGlc,slc=isSlc,nt=isNT)))
  if blockN==3:
    writer.vgprPool.checkIn(pack)
    del writer._mxfp8WidePack
  return m




def wide_output_store_validate_dependencies(printRejectionReason, state):
    if mxopt.variant(state,"wide-output-store") == "n32":
        return not (state.get("MxDescriptorM") in {1152,1792} and state.get("MxDescriptorN") == 32
            and mxopt.variant(state,"last-arrival-splitk") == "n32"
            and mxopt.variant(state,"splitk-reducer-store") == "n32")
    if mxopt.variant(state,"wide-output-store") == "splitk128":
        return False
    """Select the reject incompatible store path."""
    return mxopt.wide_output_store.wide_output_store_reject_incompatible_store(printRejectionReason, state)


def wide_output_store_can_store_orphan_rows(writer):
    return (getattr(writer.parentWriter, "_mxfp8FixedStoreOwner", False)
            and writer._fusedFullTileNoGuards())


def wide_output_store_splitk128_emit(emit, value, scalar, kernel):
    emit(f'v_and_b32 v{value+25}, 16, v[vgprSerial]')
    emit(f'v_cmp_ne_u32 vcc, 0, v{value+25}')
    emit(f'v_and_b32 v{value+26}, 63, v[vgprSerial]')
    emit(f'v_xor_b32 v{value+26}, 16, v{value+26}')
    emit(f'v_lshlrev_b32 v{value+26}, 2, v{value+26}')
    for i,(even,odd) in enumerate(((18,16),(19,17),(22,20),(23,21))):
        emit(f'v_cndmask_b32 v{value+28+i}, v{value+even}, v{value+odd}, vcc')
    for i in range(4):
        emit(f'ds_bpermute_b32 v{value+32+i}, v{value+26}, v{value+28+i}')
    emit(f'v_cndmask_b32_e64 v{value+27}, 0, 24, vcc')
    emit(f'v_add_u32 v{value+27}, v{value+24}, v{value+27}')
    emit('s_waitcnt lgkmcnt(0)')
    for i,(even,odd) in enumerate(((16,32),(17,33),(32,18),(33,19),(20,34),(21,35),(34,22),(35,23))):
        emit(f'v_cndmask_b32 v{value+36+i}, v{value+even}, v{value+odd}, vcc')
    bits = ' nt' if kernel['NonTemporalD'] & 4 else ''
    for chunk in range(2):
        offset = '0' if chunk == 0 else f's{scalar}'
        first = value+36+4*chunk
        emit(f'buffer_store_dwordx4 v[{first}:{first+3}], v{value+27}, s[sgprSrdD:sgprSrdD+3], {offset} offen offset:0{bits}')
def wide_output_store_n2048_config(kernel):
    return (mxopt.variant(kernel, 'wide-output-store') == 'n2048'
            and mxopt.common.common_has_n2048_tile(kernel))


def wide_output_store_n2048_gate(batch):
    return wide_output_store_n2048_config(batch.kernel) and batch._fusedFullTileNoGuards()


def wide_output_store_n2048_pack(batch, sum0, sum1, prefix, block_n):
    module = Module('16bitSubtilePairedStorePhase1')
    pack = batch.parentWriter.vgprPool.checkOutAligned(6,4,tag='n2048 wide output pack',preventOverflow=False)
    batch._mxoptN2048WidePack, batch._mxoptN2048WideN = pack, block_n
    for group, source in enumerate((sum0,sum1)):
        for half in range(2):
            module.add(VCvtPkF32toBF16(dst=vgpr(pack+group*2+half),
                src0=vgpr('ValuC+'+str(source+half*2-prefix)),
                src1=vgpr('ValuC+'+str(source+half*2+1-prefix))))
    address, temporary = pack+4,pack+5
    module.add(VBfeU32(dst=vgpr(address),src0=vgpr('Serial'),src1=4,src2=1))
    module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=4,src=vgpr(address)))
    module.add(VBfeU32(dst=vgpr(temporary),src0=vgpr('Serial'),src1=5,src2=1))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(temporary),shiftHex=3,src1=vgpr(address)))
    module.add(VLShiftRightB32(dst=vgpr(temporary),shiftHex=6,src=vgpr('Serial')))
    module.add(VLShiftLeftAddU32(dst=vgpr(address),src0=vgpr(temporary),shiftHex=5,src1=vgpr(address)))
    with batch.parentWriter.allocTmpSgpr(1,tag='n2048 output feature origin') as lease:
        module.add(SLShiftLeftB32(dst=sgpr(lease.idx),src=sgpr('WorkGroup0'),shiftHex=7))
        module.add(VAddU32(dst=vgpr(address),src0=sgpr(lease.idx),src1=vgpr(address)))
    module.add(VAndB32(dst=vgpr(temporary),src0=15,src1=vgpr('Serial')))
    module.add(VMulLOU32(dst=vgpr(temporary),src0=vgpr(temporary),src1=sgpr('StrideD1J')))
    module.add(VAddU32(dst=vgpr(address),src0=vgpr(temporary),src1=vgpr(address)))
    module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=1,src=vgpr(address)))
    return module


def wide_output_store_n2048_commit(batch):
    writer = batch.parentWriter
    pack, block_n = batch._mxoptN2048WidePack,batch._mxoptN2048WideN
    module = Module('16bitSubtilePairedStorePhase2')
    module.add(VPermlane16SwapB32(dst=vgpr(pack),src=vgpr(pack+2)))
    module.add(VPermlane16SwapB32(dst=vgpr(pack+1),src=vgpr(pack+3)))
    with writer.allocTmpSgpr(5,alignment=4,tag='n2048 wide output SRD') as lease:
        resource, offset = lease.idx,lease.idx+4
        module.add(SMovB64(dst=sgpr(resource,2),src=sgpr('AddressD',2)))
        module.add(SMovB32(dst=sgpr(resource+2),src=2048*1152*2))
        module.add(SMovB32(dst=sgpr(resource+3),src='Srd127_96'))
        module.add(SMulI32(dst=sgpr(offset),src0=sgpr('WorkGroup1'),src1=96))
        module.add(SAddU32(dst=sgpr(offset),src0=sgpr(offset),src1=block_n*16))
        module.add(SMulI32(dst=sgpr(offset),src0=sgpr(offset),src1=sgpr('StrideD1J')))
        module.add(SLShiftLeftB32(dst=sgpr(offset),src=sgpr(offset),shiftHex=1))
        module.add(SNop(1))
        module.add(BufferStoreB128(src=vgpr(pack,4),vaddr=vgpr(pack+4),saddr=sgpr(resource,4),soffset=sgpr(offset),
            mubuf=MUBUFModifiers(offen=True,nt=bool(batch.kernel['NonTemporalD'] & 4))))
        module.add(SNop(0))
    writer.vgprPool.checkIn(pack)
    return module
