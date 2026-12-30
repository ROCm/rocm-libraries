################################################################################
#
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

import rocisa
from ..ExecutionPolicy import isPersistent
from rocisa.code import Label, Module, RegSet, TextBlock
from rocisa.container import SMEMModifiers, VOP3PModifiers, MUBUFModifiers, GLOBALModifiers, \
  DPPModifiers, SDWAModifiers, replaceHolder, EXEC, VCC, vgpr, sgpr, ContinuousRegister, mgpr, MemTokenData
from rocisa.enum import CvtType, HighBitSel, RoundType, SaturateCastType, SelectBit, CacheScope
from rocisa.instruction import BufferAtomicAddF32, BufferAtomicCmpswapB32, \
  GlobalAtomicIncU32Saddr, GlobalLoadB32, GlobalStoreB32, SLoadB64, SLoadB128, \
  BufferAtomicCmpswapB64, BufferStoreB16, BufferStoreB32, BufferStoreB64, BufferStoreB128, \
  DSBPermuteB32, FlatAtomicCmpswapB32, \
  SAddCU32, SAddU32, SAddU64, SAndB32, \
  SAndB64, SAtomicDec, SAtomicInc, SBarrier, SBfmB32, SBfmB64, SBitcmp1B32, SBranch, \
  SCBranchExecNZ, SCBranchExecZ, \
  SCBranchSCC0, SCBranchSCC1, SCBranchVCCNZ, SCmpGtU32, SCmpLgU32, SCmpLgU64, SCmpKGtU32, SCSelectB32, SCmpEQI32, SCmpEQU32, SCmpEQU64, SCmpGtI32, SCmpLeI32, SCmpLeU32, SMinU32, SEndpgm, \
  SAndN2B32, SCmpLtI32, SCBranchVCCZ, SCmpLtU32, SSubBU32, GlobalInv, \
  SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SLShiftRightB64, SMovB32, SMovB64, SMulHIU32, SMulI32, \
  SNop, SOrB32, SOrB64, SOrSaveExecB32, SOrSaveExecB64, SSleep, SSubI32, SSubU32, \
  SSwapPCB64, SWaitCnt, SWaitAlu, VAShiftRightI32, VAddCCOU32, VAddCOU32, VAddF32, VAddF64, \
  VAddI32, VAddPKF16, VAddPKF32, VAddU32, VBfeI32, VCmpEQU32, VCmpGEI32, VCmpGtU32, \
  VCmpNeU32, VCmpNeU64, VCndMaskB32, VCvtBF8toF32, VCvtF16toF32, VCvtF32toF16, VCvtF32toI32, \
  VCvtFP8toF32, VCvtI32toF32, VCvtPkBF8toF32, VCvtPkF32toBF16, VCvtPkF32toFP16, VCvtPkFP8toF32, \
  VFmaF32, VFmaF64, VFmaPKF32, VMixMacF32, VAndB32, VLShiftLeftB32, VPermlane16SwapB32, VPermlane32SwapB32, \
  VLShiftRightB32, VMacF32, VSubU32, VMaxF32, VMovB32, VMovB64, VMulF32, VMulF64, \
  VMulLOU32, VMulPKF16, VMulPKF32, VPackF16toB32, VReadfirstlaneB32, VRndneF32, VCvtBF16toFP32
from rocisa.functions import scalarUInt32DivideAndRemainder, vectorStaticMultiply

from ..Common import DataDirection, SemanticVersion, isSubtileMultiDU, \
    isMxf4SubtilePath, lsuPublishedVgprs, plsinStoreScope
from ..Common.DataType import DataType
from ..Common.Utilities import storeCachelineAlignEnabled  # also imported from here by other modules
from .Subtile import SubtileModTileStore
from .Subtile.SubtileScaleEmit import isModSlot, modTileDim, modTileDistance, modTileRequire
from ..Component import GlobalWriteComponents
from ..Component import Component
from ..SolutionStructs import Solution
from ..Activation import ActivationModule
from ..AsmStoreState import StoreState
from ..AsmAddressCalculation import AddrCalculation
from ..Components.PackData import formatting, PackData_F16, PackData_BF16, PackData_FLOAT8, PackData_FLOAT8_fnuz
from ..Components.TDMStoreInst import emitTDMStoreFlush, emitTDMStoreLoadC, emitTDMStoreLoadCElement, emitTDMStoreSetup, emitTDMStoreStaging, \
  hasEpilogueSideEffects, storeRemapVectorWidth, tdmStorePitch
from rocisa.instruction import ECvtF16toF32, ECvtPkFP8toF32, ECvtPkBF8toF32, ECvtFP8toF32, ECvtBF8toF32
# Width-neutral wave-mask ops (W2): rocisa ctor picks b32/b64 from the wave size,
# so the front-end no longer hard-selects by WavefrontSize.
from rocisa.instruction import SMovMask, SOrMask, SAndMask, SOrSaveExecMask, SBfmMask
from ..KernelWriterModules import hasSequentialValuC, accToArchMapper, getAccToArchLen
from ..SolutionStructs.Problem import bespokeNarrowing
from ..ir import logical_region, maybe_logical_leaf
from .FusedA2ALayout import FUSED_A2A_COUNTER1_OFFSET, FUSED_A2A_COUNTER2_OFFSET, \
  FUSED_A2A_COUNTER3_OFFSET, FUSED_A2A_CURSOR_BYTES, FUSED_A2A_DRAIN_RECV, FUSED_A2A_DRAIN_SEND, \
  FUSED_A2A_MAX_RANKS, FUSED_A2A_OUTBOUND_OFFSET, fusedA2AKernArgLayout
from .SdmaPacketEmitter import ATOMIC_PACKET_DWORDS, COPY_DW_DST, COPY_DW_SRC, COPY_PACKET_DWORDS, \
  SIGNAL_DW_ADDR, SdmaPacketEmitter
from .SdmaRingEmitter import CURSOR_PAIR_BYTES, OFF_bufPtr, OFF_flagPtr, OFF_queueBuf, PEER_GROUP_BYTES, \
  SdmaRingEmitter

from copy import deepcopy
from math import ceil, log2, gcd


# Store optimization: replace `ds_bpermute x4 + s_waitcnt +
# v_permlane32_swap x2` with a two-`v_permlane16_swap` shuffle on eligible gfx950
# paired dwordx4 stores. This changes the cross-lane assembly AND the per-lane store
# row address. Orphan/scalar stores use a separate, already LDS-free path.


def plsinStorePermlane16Active(kernel, weaveGroups) -> bool:
    """Whether this store emission uses the ``v_permlane16_swap`` shuffle.

    gfx950 wave64 MI16 paired stores use permlane16 by default. MT320x256 is
    the exception: its serial store (plain NLL / post-loop / Lend fused) has
    only ``s_nop 0`` between ``buffer_store_dwordx4`` (reads ``vPack``) and the
    next pair's ``v_cvt_pk``, which is not a reliable WAR fence. Keep
    ``ds_bpermute`` + ``s_waitcnt`` on those arms -- unless the store cacheline align is on:
    the cacheline align needs the permlane16 layout, so those arms take it too and the fence
    is widened to the two wait states a dwordx4 store's data registers require
    (``serialStoreFenceWaitStates``).

    Fused PLSIN Weave is eligible: last-K MFMAs sit in the pair gaps, so the
    next convert cannot overwrite ``vPack`` until the store has latched.
    ``weaveGroups is not None`` is the same predicate that selects the woven
    paired-store emitter.
    """
    # gfx950 + MI16 is not specific enough on its own: MX-fp8 subtile kernels
    # match it too, and the ones without a fused store must stay on develop's
    # ds_bpermute path. plsinStoreScope admits fp8 only once PLSIN is on, where
    # the pair gaps hold last-K MFMAs and the WAR fence argument above applies.
    if not plsinStoreScope(kernel):
        return False
    isa = tuple(kernel.get("ISA", ()))
    if len(isa) < 3 or not rocisa.archCapsForIsa(isa[:3]).get("HasPermlane16Swap"):
        return False
    if kernel.get("MatrixInstM") != 16:
        return False
    if _isSerialFenceTile(kernel):
        return weaveGroups is not None or storeCachelineAlignEnabled(kernel)
    return True


def _isSerialFenceTile(kernel) -> bool:
    return kernel.get("MacroTile0") == 320 and kernel.get("MacroTile1") == 256


def _isGfx950(kernel) -> bool:
    return tuple(kernel.get("ISA", ())) == (9, 5, 0)


def serialStoreFenceWaitStates(kernel, weaveGroups) -> int:
    """Wait states between a paired ``buffer_store_dwordx4`` and the next pair's
    convert into the same pack quad. One wherever the store already uses permlane16;
    two where only the store cacheline align put the serial store on it. Gated on
    ``plsinStorePermlane16Active`` (HasPermlane16Swap archCap) so the widened fence stays on the
    gfx950 cacheline align path -- off gfx950 the serial store keeps ds_bpermute and never needs it."""
    if (_isSerialFenceTile(kernel) and weaveGroups is None and storeCachelineAlignEnabled(kernel)
            and plsinStorePermlane16Active(kernel, weaveGroups)):
        return 2
    return 1


def _scmpGtU32(writer, src, imm, comment=""):
    """ISA-aware scalar compare: s_cmpk_gt_u32 when available, else s_cmp_gt_u32 via temp SGPR."""
    if writer.states.asmCaps["HasSCMPK"]:
        return SCmpKGtU32(src=src, simm16=imm, comment=comment)
    else:
        module = Module("scmpGtU32")
        tmpSgpr = writer.sgprPool.checkOut(1, preventOverflow=False)
        module.add(SMovB32(dst=sgpr(tmpSgpr), src=imm))
        module.add(SCmpGtU32(src0=src, src1=sgpr(tmpSgpr), comment=comment))
        writer.sgprPool.checkIn(tmpSgpr)
        return module

def emitFusedA2AGate(module, kw, localLabelName, amTilesSgpr=None):
  """Emit the runtime FusedA2A=GemmA2A PUSH/local dispatch gate into `module`:
  branch to localLabelName when WorkGroup0 >= AM_tiles (local WG), else fall
  through (PUSH WG). AM_tiles = FusedAM >> log2(MT0).

  Pass amTilesSgpr to keep AM_tiles live for the caller (the handshake's DRAIN
  guard reuses it); otherwise a scratch SGPR is taken and released here."""
  layout    = fusedA2AKernArgLayout()
  fusedBase = kw.states.fusedA2AKernArgBase
  mt0       = kw.states.kernel["MacroTile0"]
  log2mt0   = int(log2(mt0))
  ownScratch = amTilesSgpr is None
  tmpS = kw.sgprPool.checkOut(1, tag="fusedA2A_dispatchGate", preventOverflow=False) \
         if ownScratch else amTilesSgpr
  module.addComment0("fused-A2A dispatch: runtime gate WorkGroup0 < (FusedAM/MT0) ? PUSH : local")
  module.add(kw.argLoader.loadKernArg(tmpS, "KernArgAddress",
    sgprOffset=hex(fusedBase + layout["FusedAM"]), dword=1))
  module.add(SWaitCnt(kmcnt=0, comment="wait FusedAM"))
  module.add(SLShiftRightB32(dst=sgpr(tmpS), shiftHex=log2mt0, src=sgpr(tmpS),
                             comment=f"AM_tiles = FusedAM >> log2(MT0={mt0})"))
  module.add(SCmpLeU32(src0=sgpr(tmpS), src1=sgpr("WorkGroup0"),
                       comment="AM_tiles <= WorkGroup0? (this WG's M-tile outside the PUSH region)"))
  module.add(SCBranchSCC1(labelName=localLabelName,
                          comment="WorkGroup0 >= AM_tiles -> local store"))
  if ownScratch:
    kw.sgprPool.checkIn(tmpS)

class FusedA2ADirect:
  """Registers and per-replay state of the gfx1250 GemmA2A direct stores (one PUSH replay)."""
  def __init__(self, kw):
    self.srdRecv = kw.sgprPool.checkOutAligned(4, 4, tag="fusedA2A_dwSrdRecv", preventOverflow=False)
    self.dwStep = kw.sgprPool.checkOut(1, tag="fusedA2A_dwStep", preventOverflow=False)
    self.dwLane = kw.vgprPool.checkOut(1, tag="fusedA2A_dwLane")
    self.dstRank = kw.sgprPool.checkOut(1, tag="fusedA2A_dwDstRank", preventOverflow=False)
    self.labelBase = kw.labels.getNameInc("fusedA2A_dw")
    self.coldBlocks = []
    self.rowSum = 0
    self.live = True

  def checkIn(self, kw):
    if self.live:
      kw.sgprPool.checkIn(self.srdRecv)
      kw.sgprPool.checkIn(self.dwStep)
      kw.vgprPool.checkIn(self.dwLane)
      self.live = False
    if self.dstRank is not None:
      kw.sgprPool.checkIn(self.dstRank)
      self.dstRank = None

  def takeDstRank(self):
    """The SGPR holding dst_rank, with FusedPeerGroupPtr at its peer group; the caller checks it in."""
    dstRank, self.dstRank = self.dstRank, None
    return dstRank

def emitFusedA2ADirectPrologue(module, kw, regs):
  """PUSH-entry prologue of the direct stores. DwStep = 0 unless peer_queueBuf[dst_rank] is
  null; then DwStep = n_shard*bpe, SrdRecv = the rows [w1*MT1, min(N, (w1+1)*MT1)) of slab
  src=my_rank in peer_bufPtr[dst_rank], and DwLane = ((coord1 - w1*MT1 - dst_rank)*n_shard
  + coord0)*bpe. Leaves dst_rank in regs.dstRank and its peer group offset in FusedPeerGroupPtr."""
  assert OFF_queueBuf == OFF_bufPtr + 8
  layout    = fusedA2AKernArgLayout()
  fusedBase = kw.states.fusedA2AKernArgBase
  mt1       = kw.states.kernel["MacroTile1"]
  log2bpe   = int(log2(kw.states.bpeCexternal))
  assert (kw.states.kernel["MacroTile0"] << log2bpe) % 128 == 0
  srd, step, lane = regs.srdRecv, regs.dwStep, regs.dwLane
  endLabel = Label(regs.labelBase + "_pro_end", "fused-A2A: end of the direct-store prologue")
  dstRank = regs.dstRank
  tmp = kw.sgprPool.checkOut(3, tag="fusedA2A_dwTmp", preventOverflow=False)
  module.addComment1("fused-A2A direct stores: DwStep != 0 iff peer_queueBuf[dst_rank] is null")
  module.add(SMovB32(dst=sgpr(step), src=0, comment="DwStep = 0"))
  emitFusedA2ADstRankScan(module, kw, dstRank, "FusedNShard", tmp + 1)
  module.add(SMulI32(dst=sgpr("FusedPeerGroupPtr"), src0=sgpr(dstRank), src1=PEER_GROUP_BYTES,
                     comment="dst_rank * %d (peer group stride)" % PEER_GROUP_BYTES))
  module.add(SLoadB128(dst=sgpr(srd, 4), base=sgpr("KernArgAddress", 2), soffset=sgpr("FusedPeerGroupPtr"),
                       smem=SMEMModifiers(offset=fusedBase + layout["peer_0_flagPtr"] + OFF_bufPtr),
                       comment="peer_bufPtr[dst_rank], peer_queueBuf[dst_rank]"))
  module.add(kw.argLoader.loadKernArg(tmp, "KernArgAddress",
    sgprOffset=hex(fusedBase + layout["FusedMyRank"]), dword=1))
  module.add(SWaitCnt(kmcnt=0, comment="wait peer_bufPtr, peer_queueBuf, FusedMyRank"))
  module.add(SCmpLgU64(src0=sgpr(srd + 2, 2), src1=0, comment="dst_rank has a queue?"))
  module.add(SCBranchSCC1(labelName=endLabel.getLabelName(), comment="queue -> no direct stores"))
  module.add(SLShiftLeftB32(dst=sgpr(tmp + 1), src=sgpr("WorkGroup1"), shiftHex=int(log2(mt1)),
                            comment=f"w1*MT1({mt1})"))
  module.add(SSubU32(dst=sgpr(tmp + 2), src0=sgpr("SizesFree+1"), src1=sgpr(tmp + 1), comment="N - w1*MT1"))
  module.add(SMinU32(dst=sgpr(tmp + 2), src0=sgpr(tmp + 2), src1=mt1, comment="rows of this tile"))
  module.add(SLShiftLeftB32(dst=sgpr(step), src=sgpr("FusedNShard"), shiftHex=log2bpe,
                            comment="DwStep = n_shard * bpe"))
  module.add(SLShiftRightB32(dst=sgpr(srd + 2), src=sgpr("FusedNShard"), shiftHex=7 - log2bpe,
                             comment="DwStep >> 7"))
  module.add(SMulI32(dst=sgpr(srd + 2), src0=sgpr(srd + 2), src1=sgpr(tmp + 2),
                     comment="num_records >> 7 = rows * DwStep >> 7"))
  module.add(SMovB32(dst=sgpr(srd + 3), src="Srd127_96", comment="Set bits 127_96 in SRD"))
  module.add(SAddU32(dst=sgpr(tmp + 2), src0=sgpr(tmp + 1), src1=sgpr(dstRank), comment="w1*MT1 + dst_rank"))
  module.add(VSubU32(dst=vgpr(lane), src0=vgpr(kw.vgprs.coord1), src1=sgpr(tmp + 2),
                     comment="coord1 - w1*MT1 - dst_rank"))
  module.add(VMulLOU32(dst=vgpr(lane), src0=vgpr(lane), src1=sgpr("FusedNShard"), comment="* n_shard"))
  module.add(VAddU32(dst=vgpr(lane), src0=vgpr(lane), src1=vgpr(kw.vgprs.coord0), comment="+ coord0"))
  module.add(VLShiftLeftB32(dst=vgpr(lane), shiftHex=log2bpe, src=vgpr(lane), comment="DwLane (bytes)"))
  module.add(SMulI32(dst=sgpr(tmp), src0=sgpr(tmp), src1=sgpr("SizesFree+1"), comment="my_rank * N"))
  module.add(SAddU32(dst=sgpr(tmp), src0=sgpr(tmp), src1=sgpr(tmp + 1), comment="+ w1*MT1"))
  module.add(SMulHIU32(dst=sgpr(tmp + 2), src0=sgpr(tmp), src1=sgpr(step), comment="* DwStep (hi)"))
  module.add(SMulI32(dst=sgpr(tmp), src0=sgpr(tmp), src1=sgpr(step), comment="* DwStep (lo)"))
  module.add(SAddU32(dst=sgpr(srd), src0=sgpr(srd), src1=sgpr(tmp), comment="SrdRecv base lo"))
  module.add(SAddCU32(dst=sgpr(srd + 1), src0=sgpr(srd + 1), src1=sgpr(tmp + 2), comment="SrdRecv base hi"))
  module.add(SAndB32(dst=sgpr(srd + 1), src0=sgpr(srd + 1), src1=hex(0x1ffffff),
                     comment="base[56:32], num_records[6:0] = 0"))
  module.add(endLabel)
  kw.sgprPool.checkIn(tmp)

def emitFusedRSGate(module, recvLabelName):
  """Emit the FusedA2A=GemmRS store-pass gate: branch to recvLabelName when FusedRSDst < 0."""
  module.addComment0("fused-RS dispatch: FusedRSDst < 0 ? RECV : PUSH")
  module.add(SCmpLtI32(src0=sgpr("FusedRSDst"), src1=0, comment="FusedRSDst < 0? (own segment)"))
  module.add(SCBranchSCC1(labelName=recvLabelName, comment="own segment -> RECV pass"))

FUSED_RS_POLL_SLEEP = 16

def fusedA2ALoadFlagBaseByRank(module, kw, flagBaseSgpr, rankSgpr, groupOffSgpr):
  """flagBaseSgpr (4-aligned quad) = peer_<rank>_flagPtr, peer_<rank>_bufPtr; groupOffSgpr = rank's peer
  group offset."""
  module.add(SMulI32(dst=sgpr(groupOffSgpr), src0=sgpr(rankSgpr), src1=PEER_GROUP_BYTES,
                     comment="rank * %d (peer group stride)" % PEER_GROUP_BYTES))
  fusedA2ALoadFlagBase(module, kw, flagBaseSgpr, groupOffSgpr)

def fusedA2ALoadFlagBase(module, kw, flagBaseSgpr, groupOffSgpr):
  """Load the flag and recv bases of the peer group at groupOffSgpr into flagBaseSgpr."""
  layout = fusedA2AKernArgLayout()
  fusedBase = kw.states.fusedA2AKernArgBase

  imm = fusedBase + layout["peer_0_flagPtr"] + OFF_flagPtr
  assert imm != 0, "peer-group load immediate must be nonzero"
  module.add(SLoadB128(dst=sgpr(flagBaseSgpr, 4), base=sgpr("KernArgAddress", 2),
                       soffset=sgpr(groupOffSgpr), smem=SMEMModifiers(offset=imm),
                       comment="peer flag + recv base"))
  module.add(SWaitCnt(kmcnt=0, comment="wait peer flag + recv base load"))

def fusedRSSlotBytes(module, dst, x, name):
  """dst (SGPR pair) = x * segN * M * 2, the byte offset of receive slot x."""
  module.add(SMulI32(dst=sgpr(dst), src0=sgpr(x), src1=sgpr("FusedNShard"), comment="fused-RS: %s * segN" % name))
  module.add(SMulHIU32(dst=sgpr(dst + 1), src0=sgpr(dst), src1=sgpr("SizesFree+0"),
                       comment="fused-RS: %s * segN * M (hi)" % name))
  module.add(SMulI32(dst=sgpr(dst), src0=sgpr(dst), src1=sgpr("SizesFree+0"),
                     comment="fused-RS: %s * segN * M (lo)" % name))
  module.add(SLShiftLeftB64(dst=sgpr(dst, 2), src=sgpr(dst, 2), shiftHex=1, comment="fused-RS: in bytes"))

def fusedRSOtherSourcesExec(module, tmp, rankW):
  """EXEC = ((1 << W) - 1) & ~(1 << myRank), one lane per other source; rankW = (FusedMyRank, FusedW)."""
  module.add(SBfmB32(dst=sgpr(tmp), src0=sgpr(rankW + 1), src1=0, comment="fused-RS: (1 << W) - 1"))
  module.add(SBfmB32(dst=sgpr(tmp + 1), src0=1, src1=sgpr(rankW), comment="fused-RS: 1 << myRank"))
  module.add(SAndN2B32(dst=sgpr(tmp), src0=sgpr(tmp), src1=sgpr(tmp + 1),
                       comment="fused-RS: one lane per other source"))
  module.add(SMovB32(dst=EXEC(), src=sgpr(tmp), comment="fused-RS: EXEC = other sources"))

def fusedRSFlagPoll(module, flagBase, vOff, vVal, comment, want):
  """One system-scope read of flag[lane] of the flag block at flagBase; VCC = the lanes whose flag lacks a bit
  of the SGPR `want`."""
  module.add(VLShiftLeftB32(dst=vgpr(vOff), shiftHex=2, src=vgpr("Serial"),
                            comment="fused-RS: lane j -> flag slot j"))
  module.add(GlobalLoadB32(dst=vgpr(vVal), vaddr=vgpr(vOff), saddr=sgpr(flagBase, 2),
                           modifier=GLOBALModifiers(offset=0, scope=CacheScope.SCOPE_SYS), comment=comment))
  module.add(SWaitCnt(vlcnt=0, comment="fused-RS: wait flag poll"))
  module.add(VAndB32(dst=vgpr(vVal), src0=sgpr(want), src1=vgpr(vVal), comment="fused-RS: flag[lane] & band bit"))
  module.add(VCmpNeU32(VCC(), sgpr(want), vgpr(vVal), comment="fused-RS: band bit missing?"))

def fusedRSBand(module, dst, ck):
  """The SGPR holding this work-group's absolute band, WorkGroup1 >> log2(ck): WorkGroup1, or dst."""
  if ck == 1:
    return "WorkGroup1"
  module.add(SLShiftRightB32(dst=sgpr(dst), shiftHex=int(log2(ck)), src=sgpr("WorkGroup1"),
                             comment="fused-RS: band = WorkGroup1 >> log2(Ck=%u)" % ck))
  return dst

def fusedRSBandBit(module, dst, bandS, rankS):
  """dst = 1 << (bandS - rankS * segBands), the bit of absolute band bandS in owner rankS's flag slots."""
  module.add(SMulI32(dst=sgpr(dst), src0=sgpr(rankS), src1=sgpr("FusedTokenTiles"),
                     comment="fused-RS: owner's first band = owner * segBands"))
  module.add(SSubU32(dst=sgpr(dst), src0=sgpr(bandS), src1=sgpr(dst), comment="fused-RS: band in the segment"))
  module.add(SBfmB32(dst=sgpr(dst), src0=1, src1=sgpr(dst), comment="fused-RS: band bit"))

def emitFusedRSRecvWait(module, kw):
  """FusedA2A=GemmRS RECV wait, once before a store code tree. A RECV work-group
  (FusedRSDst < 0) loads FusedMyRank, FusedW and FusedRSRecvDelta = peer_<myRank>_bufPtr - AddressD -
  myRank*segN*M*2 bytes; with W > 1, wave 0 invalidates to system scope and polls this card's flag block
  (one lane per other source, system scope) until every slot has the bit of the work-group's band, and
  every wave passes a barrier. Returns the SGPR pairs (FusedMyRank, FusedW) and FusedRSRecvDelta."""
  assert kw.states.kernel["WavefrontSize"] == 32, "FusedA2A=GemmRS RECV wait builds a wave32 EXEC mask"
  layout = fusedA2AKernArgLayout()
  fusedBase = kw.states.fusedA2AKernArgBase
  endLabel = Label(kw.labels.getNameInc("fusedRS_recv_wait_end"), "")
  syncLabel = Label(kw.labels.getNameInc("fusedRS_recv_sync"), "")
  pollLabel = Label(kw.labels.getNameInc("fusedRS_recv_poll"), "")
  arrivedLabel = Label(kw.labels.getNameInc("fusedRS_recv_arrived"), "")
  rankW = kw.sgprPool.checkOutAligned(2, 2, tag="fusedRS_recvRankW", preventOverflow=False)
  delta = kw.sgprPool.checkOutAligned(2, 2, tag="fusedRS_recvDelta", preventOverflow=False)
  flagBase = kw.sgprPool.checkOutAligned(4, 4, tag="fusedRS_recvFlagBase", preventOverflow=False)
  tmp = kw.sgprPool.checkOutAligned(2, 2, tag="fusedRS_recvTmp", preventOverflow=False)

  module.addComment1("fused-RS RECV wait")
  module.add(SCmpLtI32(src0=sgpr("FusedRSDst"), src1=0, comment="fused-RS RECV wait: own segment?"))
  module.add(SCBranchSCC0(labelName=endLabel.getLabelName(), comment="fused-RS: PUSH unit -> no wait"))
  module.add(SLoadB64(dst=sgpr(rankW, 2), base=sgpr("KernArgAddress", 2),
                      soffset=hex(fusedBase + layout["FusedMyRank"]), comment="fused-RS: FusedMyRank, FusedW"))
  module.add(SWaitCnt(kmcnt=0, comment="fused-RS: wait FusedMyRank, FusedW"))
  fusedA2ALoadFlagBaseByRank(module, kw, flagBase, rankW, tmp)
  module.add(SSubU32(dst=sgpr(delta), src0=sgpr(flagBase + 2), src1=sgpr("AddressD"),
                     comment="fused-RS: recv base - AddressD (lo)"))
  module.add(SSubBU32(dst=sgpr(delta + 1), src0=sgpr(flagBase + 3), src1=sgpr("AddressD+1"),
                      comment="fused-RS: recv base - AddressD (hi)"))
  fusedRSSlotBytes(module, tmp, rankW, "myRank")
  module.add(SSubU32(dst=sgpr(delta), src0=sgpr(delta), src1=sgpr(tmp), comment="fused-RS: FusedRSRecvDelta (lo)"))
  module.add(SSubBU32(dst=sgpr(delta + 1), src0=sgpr(delta + 1), src1=sgpr(tmp + 1),
                      comment="fused-RS: FusedRSRecvDelta (hi)"))
  module.add(SCmpEQU32(src0=sgpr(rankW + 1), src1=1, comment="fused-RS: W == 1?"))
  module.add(SCBranchSCC1(labelName=endLabel.getLabelName(), comment="fused-RS: W == 1 -> nothing to receive"))

  module.add(VReadfirstlaneB32(dst=sgpr(tmp), src=vgpr("Serial"), comment="fused-RS: wave 0 polls"))
  module.add(SCmpEQU32(src0=sgpr(tmp), src1=0, comment="fused-RS: wave 0?"))
  module.add(SCBranchSCC0(labelName=syncLabel.getLabelName(), comment="fused-RS: other waves -> barrier"))
  fusedRSOtherSourcesExec(module, tmp, rankW)
  want = tmp
  fusedRSBandBit(module, want, fusedRSBand(module, tmp + 1, kw.states.kernel["ClusterDim"][1]), rankW)
  vOff = kw.vgprPool.checkOut(1, tag="fusedRS_recvPollOff")
  vVal = kw.vgprPool.checkOut(1, tag="fusedRS_recvPollVal")
  # The poll's wait also retires the global_inv.
  module.add(GlobalInv(scope=CacheScope.SCOPE_SYS, comment="fused-RS RECV: invalidate before the poll"))
  module.add(pollLabel)
  fusedRSFlagPoll(module, flagBase, vOff, vVal, "fused-RS RECV: poll flag[lane]", want)
  module.add(SCBranchVCCZ(labelName=arrivedLabel.getLabelName(), comment="fused-RS: every source arrived"))
  module.add(SSleep(simm16=FUSED_RS_POLL_SLEEP, comment="fused-RS: back off between polls"))
  module.add(SBranch(labelName=pollLabel.getLabelName(), comment="fused-RS: poll again"))
  module.add(arrivedLabel)
  kw.vgprPool.checkIn(vVal)
  kw.vgprPool.checkIn(vOff)
  module.add(SMovB32(dst=EXEC(), src=-1, comment="fused-RS: full exec"))
  module.add(syncLabel)
  module.add(SBarrier(comment="fused-RS SDMA handshake sync: receive slots arrived"))
  module.add(endLabel)
  kw.sgprPool.checkIn(tmp)
  kw.sgprPool.checkIn(flagBase)
  return rankW, delta

def emitFusedA2ANShardLatch(module, kw, sgprName):
  """Latch AM/W into a persistent SGPR in the PROLOGUE.

  n_shard is not a kernarg: it is the quotient of two that are. W is not
  constrained to a power of two, so this is a real u32 divide rather than a
  shift, which is why it runs here -- the prologue already has kernarg loads
  in flight for the other latches, so the divide's latency overlaps them
  instead of standing exposed in the store epilogue where n_shard is read."""
  layout    = fusedA2AKernArgLayout()
  fusedBase = kw.states.fusedA2AKernArgBase
  amSgpr  = kw.sgprPool.checkOut(1, tag="fusedA2A_latchAM", preventOverflow=False)
  wSgpr   = kw.sgprPool.checkOut(1, tag="fusedA2A_latchNsW", preventOverflow=False)
  module.add(kw.argLoader.loadKernArg(amSgpr, "KernArgAddress",
    sgprOffset=hex(fusedBase + layout["FusedAM"]), dword=1))
  module.add(kw.argLoader.loadKernArg(wSgpr, "KernArgAddress",
    sgprOffset=hex(fusedBase + layout["FusedW"]), dword=1))
  module.add(SWaitCnt(kmcnt=0, comment="wait FusedAM/FusedW for the n_shard latch"))
  tmpVgpr    = kw.vgprPool.checkOut(2, tag="fusedA2A_latchNShardVgpr")
  tmpVgprRes = ContinuousRegister(tmpVgpr, 2)
  module.add(scalarUInt32DivideAndRemainder(
    qReg=sgprName, dReg=amSgpr, divReg=wSgpr, rReg=amSgpr, tmpVgprRes=tmpVgprRes,
    wavewidth=kw.states.kernel["WavefrontSize"], doRemainder=False,
    comment="FusedNShard = FusedAM / FusedW"))  # rReg unread under doRemainder=False
  kw.vgprPool.checkIn(tmpVgpr)
  kw.sgprPool.checkIn(wSgpr)
  kw.sgprPool.checkIn(amSgpr)

def emitFusedA2ADstRankScan(module, kw, dstRankSgpr, nShardSgpr, tmpSgpr):
  """dst_rank = the highest j < FUSED_A2A_MAX_RANKS with j*n_shard <= WorkGroup0*MT0.
  tmpSgpr: 2 scratch SGPRs."""
  mt0 = kw.states.kernel["MacroTile0"]
  module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=sgpr("WorkGroup0"), shiftHex=int(log2(mt0)),
                            comment=f"n_col_base_wg = WorkGroup0 * MT0({mt0})"))
  module.add(SMovB32(dst=sgpr(dstRankSgpr), src=0, comment="dst_rank = 0 (default)"))
  for j in range(1, FUSED_A2A_MAX_RANKS):
    module.add(SMulI32(dst=sgpr(tmpSgpr + 1), src0=sgpr(nShardSgpr), src1=j,
                       comment=f"cand shard_lo = {j} * n_shard"))
    module.add(SCmpLeU32(src0=sgpr(tmpSgpr + 1), src1=sgpr(tmpSgpr),
                         comment=f"shard_lo <= n_col_base_wg? (WG at or above rank {j})"))
    module.add(SCSelectB32(dst=sgpr(dstRankSgpr), src0=j, src1=sgpr(dstRankSgpr),
                           comment=f"dst_rank = {j} if so, else keep the current winner"))

def fusedA2ATilesPerBand(kernel):
  """Token-tiles per SDMA packet: ClusterDim[1] when it is a power of two, else 1."""
  ck = kernel["ClusterDim"][1]
  return 1 if ck & (ck - 1) else ck

def emitFusedA2ACounterPtrLatch(module, kw, sgprName, tokenTilesName):
  """Latch the counter-block base and the band count ceil(N / (MT1 * tiles per
  band)) in the PROLOGUE instead of once per work-group at the tally.
  """
  layout    = fusedA2AKernArgLayout()
  fusedBase = kw.states.fusedA2AKernArgBase
  mt1       = kw.states.kernel["MacroTile1"]
  ck        = fusedA2ATilesPerBand(kw.states.kernel)
  band      = mt1 * ck
  log2band  = int(log2(band))
  module.add(kw.argLoader.loadKernArg(sgprName, "KernArgAddress",
    sgprOffset=hex(fusedBase + layout["counter_ptr"]), dword=2))
  module.add(SAddU32(dst=sgpr(tokenTilesName), src0=sgpr("SizesFree+1"), src1=band - 1,
                     comment=f"tokenTiles = ceil(N / MT1={mt1}): N + MT1-1" if ck == 1
                             else f"bands = ceil(N / (MT1*{ck}={band})): N + band-1"))
  module.add(SLShiftRightB32(dst=sgpr(tokenTilesName), shiftHex=log2band, src=sgpr(tokenTilesName),
                             comment=f">> log2(MT1={mt1})" if ck == 1 else f">> log2(band={band})"))
  module.add(SWaitCnt(kmcnt=0, comment="wait counter_ptr"))

class GlobalWriteBatchComponent(GlobalWriteComponents):
  kernel = {"ProblemType": {"OperationType": "GEMM" }}
  def __call__(self, kernel: Solution, tPA, tPB, activation: ActivationModule, ss: StoreState, \
    batchIdx, applyAlpha, beta, edge, atomic, gwvw, atomicW, \
    batchElements, addrE, addrD, addrC, addrBias, addrScaleAVec, addrScaleBVec, addrScaleAlphaVec, isLocalBarrierInit: bool, \
    tmpVgpr, tmpVgprDynamic, cvtVgprStruct, activationSetPCStruct, activationTypeStr, batchElementSgprs, tmpSgpr, codeAccVgprRead, \
    codeMulAlpha, packdata, parentWriter, factorDim, amdClangVersion: SemanticVersion, numBatches: int,
    inter_iter_rowInc: int = 0, direct_next_rowInc: int = 0, tdmStoreLdsBase: int | None = None) -> Module:
    return GlobalWriteBatchWriter(kernel, tPA, tPB, activation, ss, batchIdx, applyAlpha, \
      beta, edge, atomic, gwvw, atomicW, \
      batchElements, addrE, addrD, addrC, addrBias, addrScaleAVec, addrScaleBVec, addrScaleAlphaVec, isLocalBarrierInit, \
      tmpVgpr, tmpVgprDynamic, cvtVgprStruct, activationSetPCStruct, activationTypeStr, batchElementSgprs, tmpSgpr, \
      codeAccVgprRead, codeMulAlpha, packdata, parentWriter, factorDim, amdClangVersion, numBatches,
      inter_iter_rowInc, direct_next_rowInc, tdmStoreLdsBase).emit()

class GlobalWriteBatchWriter:
  def __init__(self, kernel: Solution, tPA, tPB, activation: ActivationModule, ss: StoreState, \
    batchIdx, applyAlpha, beta, edge, atomic, gwvw, atomicW, \
    batchElements, addrE, addrD, addrC, addrBias, addrScaleAVec, addrScaleBVec, addrScaleAlphaVec, isLocalBarrierInit: bool, \
    tmpVgpr, tmpVgprDynamic, cvtVgprStruct, activationSetPCStruct, activationTypeStr, batchElementSgprs, tmpSgpr, codeAccVgprRead, \
    codeMulAlpha, packdata, parentWriter, factorDim, amdClangVersion: SemanticVersion, numBatches: int,
    inter_iter_rowInc: int = 0, direct_next_rowInc: int = 0, tdmStoreLdsBase: int | None = None):
    self.kernel = kernel
    self.tPA    = tPA
    self.tPB    = tPB
    self.activation = activation
    self.ss = ss
    self.batchIdx = batchIdx
    self.applyAlpha = applyAlpha
    self.beta = beta
    self.edge = edge
    self.atomic = atomic
    self.gwvw = gwvw
    self.atomicW = atomicW
    self.batchElements = batchElements
    self.addrE    = addrE
    self.addrD    = addrD
    self.addrC    = addrC
    self.addrBias = addrBias
    self.addrScaleAVec = addrScaleAVec
    self.addrScaleBVec = addrScaleBVec
    self.addrScaleAlphaVec = addrScaleAlphaVec
    self.isLocalBarrierInit  = isLocalBarrierInit
    self.activationSetPCStruct = activationSetPCStruct
    self.activationTypeStr     = activationTypeStr
    self.tmpVgpr = tmpVgpr.idx
    self.tmpVgprSize = tmpVgpr.size
    self.tmpVgprDynamic = None
    if tmpVgprDynamic:
      self.tmpVgprDynamic = tmpVgprDynamic.idx
      self.tmpVgprDynamicSize = tmpVgprDynamic.size
    self.cvtVgprStruct = cvtVgprStruct
    self.batchElementSgprs = batchElementSgprs
    self.tmpSgpr = tmpSgpr
    # SRVW+CLS: offset vgpr lives across batches (checkout in batch 0).
    self.CompactLoopStoreVgpr = getattr(parentWriter, "compactLoopStoreVgpr", -1)
    self.codeAccVgprRead = codeAccVgprRead
    self.codeMulAlpha = codeMulAlpha
    self.packdata     = packdata
    self.parentWriter = parentWriter
    self.storesIssued = 0
    self._fusedA2ADirectRecs = []
    self.factorDim = factorDim
    self.amdClangVersion = amdClangVersion

    # Stateful tracking for N-group OOB guard deduplication (_emitSubtileOobGuard).
    # The outer loop iterates N-outer / M-inner, so all M elements within a fixed N
    # group share the same N guard result.  We emit the N s_cmp/s_cbranch only once
    # per N group and skip it for subsequent M elements in the same group.
    self._subtilePrevBlockIdxN = -1       # sentinel: no group seen yet
    self._subtileNGroupSkipLabel = None   # end-of-N-group label (M cbranch target)
    self._subtileAllStoresEndLabel = None # end-of-all-stores label (N cbranch target)
    self._subtileCloadPrevD1 = -1         # sentinel: last d1 group seen in C load guard
    self._subtilePendingSrdDInc = None    # deferred SrdD incToNextRow (emitted after N-group label)
    # Staggered store: the deferred buffer_store lives on the WRITER state (see the
    # _pendingPhase2b property), not on this per-batch object -- a pair is often its own
    # write batch, so per-batch state can never carry a store across pairs.
    # Absolute row addressing: the SrdD row advance is dropped and each store
    # names its own row through soffset. See _subtileStoreSoffset.
    self._subtileAbsRowAddr = parentWriter.states.subtileAbsRowAddr
    self._alphaPerElement = {}            # elementIdx -> alpha multiply emitted just before that element's pack
    self._align8NMaskBlockIdxN = -1       # last blockIdxN for which N mask was computed
    # align8 exec mask scratch, allocated in paired-store Phase1 and freed in
    # Phase2. None outside that window, so an unpaired phase faults here rather
    # than quietly indexing SGPR 0.
    self._pairedStoreMaskSgpr = None
    # Hoisted store address: the lane-adjusted dwordx4 base
    # (addrDVgpr + lane_group*8) is identical for every paired store that shares
    # the same addrDVgpr and N-group (the M-subtile stride is carried by the MUBUF
    # immediate offset 0/64/128/192, not by addrDVgpr).  The key lives on the writer
    # state (see subtileHoistedAddrDVgpr) because this object is rebuilt per write
    # batch; an instance field invalidated the base at every batch boundary and cost
    # one recompute per batch from provably unchanged inputs.
    self.numBatches = numBatches

    # Next batch's first-elt rowInc (look-ahead at the last emitting elt). 0 = none.
    self.inter_iter_rowInc = inter_iter_rowInc
    self.direct_next_rowInc = direct_next_rowInc
    # VGPR holding this thread's LDS byte address in the staged D tile; None = buffer_store.
    self.tdmStoreLdsBase = tdmStoreLdsBase
    # With beta != 0 the TDM block loads the C tile into the staged tile and reads C from there, unless it is
    # generated as the edge block, which keeps the edge block's C loads: generateBetaModules hands a TDM block
    # edge=True only then (hasEpilogueSideEffects).
    self.tdmStoreLoadC = bool(beta) and tdmStoreLdsBase is not None and not edge
    self.storeRemap = storeRemapVectorWidth(self.kernel, tdmStoreLdsBase)

    # Internal state for GlobalWriteBatch
    # 0 for None, 1 for WorkGroupReduction = False, 2 for WorkGroupReduction = True
    self.storeBiasD = 0
    if self.parentWriter.states.useBias == DataDirection.WRITE and \
      (not self.kernel["WorkGroupReduction"]) and \
      self.kernel["ProblemType"]["BiasSrc"] == "D":
      self.storeBiasD = 1

  @property
  def needsAccumToDestConversion(self) -> bool:
    """
    Check if accumulation values need to be converted to destination type:
    1. HighPrecisionAccumulate is enabled (accumulator precision > output precision)
       e.g., F32 accumulator -> FP16/BF16/FP8/BF8/I32/I8 output
    2. _GlobalAccumulation is not 'MultipleBuffer'

    When True, the pack/convert module will be generated to perform:
    - F32 -> FP16/BF16 packing
    - F32 -> FP8/BF8 conversion (with optional stochastic rounding)
    - F32 -> I32/I8 conversion and packing
    """
    return self.kernel["ProblemType"]["HighPrecisionAccumulate"] and \
           (self.kernel["_GlobalAccumulation"] != 'MultipleBuffer')

  @property
  def skipRearrangement(self) -> bool:
    """
    Check if we can skip v_mov_b32 rearrangement and use WMMA output registers directly.

    skipRearrangement changes store to read from (elementSumIdx - elementSumIdx[0]),
    but other operations (bias, activation, alpha) work on (elementSumIdx - startVgprValu).
    These positions are only the same when no operations modify the data.

    Safe to skip rearrangement only when:
    1. MIArchVgpr is True (MFMA/WMMA writes directly to arch VGPRs)
    2. hasSequentialValuC is True (WMMA output is already sequential)
    3. needsAccumToDestConversion is False (no pack module to do the rearrangement)
    4. Not a Beta path (Beta paths need separate alpha multiply + beta*C)
    5. Not complex (real/imag are interleaved in acc VGPRs, so the relative
       offset elementSumIdx[i]-elementSumIdx[0] does not locate the imag half)
    6. Single output tile (MIWaveTile == [1,1] and VectorWidth == 1). The
       i*gwvw offset only matches the arch-VGPR layout for one contiguous block;
       with multiple wave-tiles the acc registers are grouped per tile (e.g. TN +
       2x2 read the wrong registers).
    7. CompactLoopStore is off. CLS-loop store reads acc VGPRs via
       v_movrelsd_2_b32 indexing, which relies on the rearrangement layout.
    """
    if self.parentWriter.states.useBias == DataDirection.READ or \
       self.kernel.get("CompactLoopStore", False) or \
       self.kernel.get("ActivationFuncCall", False) or \
       self.applyAlpha or \
       self.kernel["ProblemType"].get("UseScaleAlphaVec", 0) or \
       self.kernel["ProblemType"].get("UseScaleAB", "") == "Vector" or \
       self.kernel["ProblemType"].get("UseScaleCD", False) or \
       self.kernel["ProblemType"]["DataType"].isComplex():
      return False

    miWaveTile = self.kernel.get("MIWaveTile", [1, 1])
    if miWaveTile[0] != 1 or miWaveTile[1] != 1 or \
       self.kernel.get("VectorWidthA", 1) != 1 or self.kernel.get("VectorWidthB", 1) != 1:
      return False

    return self.kernel["MIArchVgpr"] and \
           hasSequentialValuC(self.kernel) and \
           not self.needsAccumToDestConversion and \
           not self.beta

  @property
  def wavelen(self) -> int:
    return self.kernel["WavefrontSize"]

  @property
  def laneSGPRC(self) -> int:
    return self.parentWriter.states.laneSGPRCount

  @property
  def tmpS01(self):
    return self.tmpSgpr

  @property
  def tmpS23(self):
    return self.tmpS01 + self.laneSGPRC

  @property
  def debugConfig(self):
    return self.parentWriter.db

  @property
  def computeDataType(self) -> DataType:
    return self.kernel["ProblemType"]["ComputeDataType"]

  @property
  def destDataType(self) -> DataType:
    return self.kernel["ProblemType"]["DestDataType"]

  @property
  def moduleName(self):
    return "globalWriteBatch (Atomic)" if self.atomic else "globalWriteBatch (Non atomic)"

  def getEdgeMovInstType(self):
    return SMovMask

  def getEdgeOrInstType(self):
    return SOrMask

  def getEdgeAndInstType(self):
    return SAndMask

  def getSOrSaveExecType(self):
    return SOrSaveExecMask

  @staticmethod
  def clsMaxNIter(kernel) -> int:
    """
    Outermost free1/N tile dim with count>1 = max CLS loop iterations.
    Inner N is unrolled in one body; looping the product would cross a non-uniform boundary.
    """
    if not kernel["EnableMatrixInstruction"]:
      return 1
    VW1 = kernel["VectorWidthB"]
    outerTT1 = kernel["MIWaveTile"][1] // VW1
    # Non-square MI (e.g. 16x32) is stored as N//miT blocks of miT x miT; the
    # block count must match AsmStoreState.getStoreElementsInfoForBatch.
    miT  = min(kernel["MatrixInstM"], kernel["MatrixInstN"])
    matrixInstBN = 1 if (kernel["MatrixInstN"] == 4) else kernel["MatrixInstBN"] * (kernel["MatrixInstN"] // miT)
    if kernel["SourceSwap"]:
      miM_ = (kernel["MatrixInstM"] * kernel["MatrixInstBM"]) if (kernel["MatrixInstM"] == 4) else miT
      miN_ = (kernel["MatrixInstN"] * kernel["MatrixInstBN"]) if (kernel["MatrixInstN"] == 4) else miT
      OPM  = miM_ * miN_ // kernel["WavefrontSize"]
      nDimsOuterToInner = [outerTT1, matrixInstBN, OPM, VW1]
    else:
      nDimsOuterToInner = [outerTT1, matrixInstBN, VW1]
    for _d in nDimsOuterToInner:
      if _d > 1:
        return _d
    return 1

  @staticmethod
  def clsEpilogVectorLoopUnsafe(kernel, factorDim) -> bool:
    """
    True when an epilogue vector read is indexed along the CLS loop's own
    iteration dimension (free1/N), so the loop cannot be formed.

    The bias / scaleAlphaVec LDS reads are emitted once, with the immediate
    offsets of the FIRST iteration (AddrCalculation.biasOffset /
    scaleAlphaVecOffset). Those immediates are coordOffset1-derived for
    factorDim == 1, and scaleB is coordOffset1-derived regardless, while the
    loop only advances SrdD and M0. Re-running such a body would re-read the
    first N group's vector for every iteration (see AsmAddressCalculation).
    factorDim == 0 is safe: coordOffset0 is fully unrolled inside one body.

    Only a bias READ takes that immediate path. A Gradient kernel WRITES a bias
    vector instead (KernelWriter sets states.useBias = WRITE) and addresses it
    through coutRowPtrBias, which emitRowPtrAdvance steps once per CLS iteration
    exactly like coutRowPtrD -- so it does not block the loop.
    """
    if not kernel.get("CompactLoopStore", False):
      return False
    if kernel["ProblemType"].get("UseScaleAB", "") == "Vector":
      return True
    biasRead = (kernel["ProblemType"].get("UseBias", 0)
                and not kernel["ProblemType"].get("Gradient", False))
    return factorDim == 1 and (biasRead or
                               kernel["ProblemType"].get("UseScaleAlphaVec", 0))

  @staticmethod
  def alignNEPBForCLS(kernel, nElem, numElementsPerBatch, gwvw, edge):
    """
    Shrink NEPB to the largest N-group divisor that still fits the existing VGPR budget.
    """
    if not (kernel.get("CompactLoopStore", False) and kernel["EnableMatrixInstruction"] and not edge):
      return numElementsPerBatch
    maxNIter = GlobalWriteBatchWriter.clsMaxNIter(kernel)
    if maxNIter <= 1 or nElem % maxNIter != 0:
      return numElementsPerBatch
    elemsPerNGroup = nElem // maxNIter
    # half/bf16 pack two elements per 32b register, so a batch must be even
    # unless gwvw already makes the ValuC count even.
    cdt = kernel["ProblemType"]["ComputeDataType"]
    needsEven = (cdt.isHalf() or cdt.isBFloat16()) and ((gwvw % 2) == 1)
    budget = min(elemsPerNGroup, max(1, numElementsPerBatch))
    for cand in range(budget, 0, -1):
      if elemsPerNGroup % cand != 0:
        continue
      if needsEven and cand > 1 and (cand % 2) != 0:
        continue
      return cand
    return numElementsPerBatch

  @staticmethod
  def computeCLSLayout(kernel, numBatches: int, numElementsPerBatch: int = None, gwvw: int = None, forceNoCompact: bool = False, flatWorkspaceWalk: bool = False, factorDim: int = 0):
    """Single source of truth for the CLS loop layout math.

    Returns (batchesPerCLSBody, iterCount, m0Step).

    Two independent constraints must both hold for a valid CLS loop:

    (A) DST/address side -- the loop can only iterate the free1/N (d1) direction.
        Each iteration advances the store SRD by one row via incToNextRow
        (SrdD += StrideD1J). The M-side tiles (outerTT0 / vw0) are emitted as
        immediate store offsets INSIDE one body, so the loop CANNOT step them.
        Hence iterCount must divide `maxNIter = clsMaxNIter(kernel)`, the OUTERMOST
        free1/N tile dimension with count > 1 (see clsMaxNIter). When maxNIter == 1
        there is no N row to step over -> single iteration. (This is why an M-only
        layout such as MIWaveTile=[6,1] must NOT loop: its "batches" step M via
        immediate offsets, and looping incToNextRow would write the wrong rows.)

    (B) SRC side -- m0Step is read straight from the acc->arch permutation the
        store emits (accToArchMapper). A store batch is a contiguous slice of
        `regsPerBatch = totalLen / numBatches` arch slots; for a candidate
        iterCount the body is `bodyLen = totalLen / iterCount` arch slots and the
        per-body src shift must be CONSTANT (arch2acc[d+bodyLen]-arch2acc[d]).

    We take the largest iterCount that divides gcd(maxNIter, numBatches) (so it
    is a whole-N-row grouping AND splits the batches evenly) and whose (B) shift
    is uniform. Otherwise a single fully-unrolled iteration (m0Step dead).
    Pass forceNoCompact=True (or flip the check below) to force iterCount = 1 when debugging.
    SRVW / StreamK are no longer excluded.
    """
    m0Step = 1
    if not kernel["EnableMatrixInstruction"]:
      return numBatches, 1, m0Step

    # forceNoCompact / single batch: no loop.
    if forceNoCompact or numBatches <= 1:
      return numBatches, 1, m0Step

    # An epilogue vector indexed along free1/N cannot be re-read by the loop.
    # flatWorkspaceWalk stores raw accumulators, so it reads no such vector.
    if not flatWorkspaceWalk and GlobalWriteBatchWriter.clsEpilogVectorLoopUnsafe(kernel, factorDim):
      return numBatches, 1, m0Step

    # (A) Only the outermost N tile loops. flatWorkspaceWalk: linear WS soffset, ignore clsMaxNIter.
    maxNIter = numBatches if flatWorkspaceWalk else GlobalWriteBatchWriter.clsMaxNIter(kernel)
    if maxNIter <= 1:
      return numBatches, 1, m0Step

    # (B) acc→arch length must divide numBatches (one body, one M0 step).
    totalLen = getAccToArchLen(kernel)
    if totalLen <= 0 or totalLen % numBatches != 0:
      return numBatches, 1, m0Step

    MIRPO = kernel["MIRegPerOut"]

    # Unequal batches cannot share one reused body.
    if not numElementsPerBatch or not gwvw:
      return numBatches, 1, m0Step
    regsPerBatch = numElementsPerBatch * gwvw
    totalVgpr = totalLen * MIRPO
    if regsPerBatch <= 0 or totalVgpr % regsPerBatch != 0 or totalVgpr // regsPerBatch != numBatches:
      return numBatches, 1, m0Step

    _, arch2acc = accToArchMapper(kernel)

    def _uniformStep(iterCount):
      # Per-body acc→arch src shift must be constant.
      if totalLen % iterCount != 0:
        return None
      bodyLen = totalLen // iterCount
      step = arch2acc[bodyLen] - arch2acc[0]
      if all(arch2acc[d + bodyLen] - arch2acc[d] == step for d in range(totalLen - bodyLen)):
        return step
      return None

    # Largest iterCount that divides gcd(maxNIter, numBatches) and has a uniform src shift.
    g = gcd(maxNIter, numBatches)
    for iterCount in range(g, 1, -1):
      if g % iterCount != 0:
        continue
      step = _uniformStep(iterCount)
      if step is not None:
        return numBatches // iterCount, iterCount, step * MIRPO

    return numBatches, 1, m0Step

  @staticmethod
  def computeBatchesPerCLSBody(kernel, numBatches: int, numElementsPerBatch: int = None, gwvw: int = None, factorDim: int = 0) -> int:
    return GlobalWriteBatchWriter.computeCLSLayout(kernel, numBatches, numElementsPerBatch, gwvw, factorDim=factorDim)[0]

  def _computeBatchesPerCLSBody(self) -> int:
    return self._computeCLSLayout()[0]

  @staticmethod
  def computeCLSIterCount(kernel, numBatches: int, numElementsPerBatch: int = None, gwvw: int = None, factorDim: int = 0) -> int:
    """CLS loop iter count = numBatches / batchesPerCLSBody. Minimum 1."""
    return GlobalWriteBatchWriter.computeCLSLayout(kernel, numBatches, numElementsPerBatch, gwvw, factorDim=factorDim)[1]

  def _computeCLSIterCount(self) -> int:
    return self._computeCLSLayout()[1]

  def _computeCLSLayout(self):
    return GlobalWriteBatchWriter.computeCLSLayout(self.kernel, self.numBatches, len(self.batchElements), self.gwvw, factorDim=self.factorDim)

  def emit(self) -> Module:
    assert self._checkAtomicPreconditions()
    module = Module(self.moduleName)
    self._prolog(module)
    if self.ss.fusedRSRecv:
      self._emitFusedRSRecvAdd(module)
    # The bias/SAV drain ordering prevents store-side LDS traffic from racing
    # cross-wave epilogue reads. Multi-DU emits the drain+barrier before
    # _emitAdd; non-multi-DU emits _emitAdd first.
    isMultiDU = isSubtileMultiDU(self.kernel)
    needsBiasSavDrain = self.kernel.get("UseSubtileImpl") and \
       (self.parentWriter.states.useBias != DataDirection.NONE or \
        self.kernel["ProblemType"].get("UseScaleAlphaVec", 0))
    # The store path can alias LDS banks a sibling wave is still reading for its
    # bias/SAV loads. dscnt is per-wave, so globalStoreWait() cannot order that:
    # single-DU paths need the barrier just as much as multi-DU ones.
    #
    # Every LDS op a store batch issues is a load: the bias/SAV staging is written
    # before the store loop, never inside it. Readers cannot race readers, so the
    # batches do not need fencing from each other. What needs fencing is the end
    # of the store against whatever rewrites LDS next -- under StreamK the same
    # workgroup goes back to the mainloop and restages A/B into that LDS while a
    # sibling wave may still be reading bias/SAV -- so one barrier on the last
    # batch covers it. Multi-DU emits its stores after the barrier and keeps the
    # per-batch placement. The assert below holds the "loads only" premise.
    #
    # Held to the MXF4 subtile path: that is the store epilogue the premise was
    # read off and measured on, so every other kernel keeps the per-batch barrier.
    isLastBatch = (self.batchIdx == self.numBatches - 1)
    needsCrossWaveBarrier = needsBiasSavDrain and \
      (isMultiDU or isLastBatch or not isMxf4SubtilePath(self.kernel))
    storesBefore = self.storesIssued
    if not isMultiDU:
      self._emitAdd(module)
    direct = self.parentWriter.states.fusedA2ADirect
    if direct is not None:
      assert not isMultiDU and not needsCrossWaveBarrier
      self._emitFusedA2ADirectBlock(module, direct, self.storesIssued - storesBefore)
    if needsCrossWaveBarrier:
      module.add(SWaitCnt(dscnt=0, comment="drain bias/SAV LDS reads"))
      module.add(SBarrier(comment="sync waves before subtile paired stores"))
    if isMultiDU:
      self._emitAdd(module)
    self._epilog(module)
    dstRankSgpr = None
    if direct is not None and isLastBatch:
      dstRankSgpr = direct.takeDstRank()
      direct.checkIn(self.parentWriter)
    if needsBiasSavDrain and not needsCrossWaveBarrier:
      assert not any(type(i).__name__.startswith(("DSStore", "DsStore"))
                     for i in module.flatitems()), \
        "store batch wrote LDS; batches can no longer share one end-of-store barrier"
    # A WG computes its whole tile across all batches, so the last batch is where
    # the tile is done and every PUSH store of this WG has been issued.
    if self.kernel["ProblemType"]["FusedA2A"] == "GemmA2A" and self.batchIdx == self.numBatches - 1:
      self._emitFusedA2AHandshake(module, dstRankSgpr)
    elif self.kernel["ProblemType"]["FusedA2A"] == "GemmRS" and self.batchIdx == self.numBatches - 1:
      self._emitFusedRSHandshake(module)
    # CompactLoopStore CLS countdown tail: emit countdown + branch + s_endpgm at
    # END of the CLS-loop body (= last batch of batchesPerCLSBody). Gated by
    # CompactLoopStore so non-CLS .s matches baseline (no CLS tail emit).
    if self.kernel["CompactLoopStore"]:
      #     updateCoord1 = (edge or multi-packed)
      if self.direct_next_rowInc != 0 and self.ss.elementAddr:
        kw = self.parentWriter
        rowInc = self.direct_next_rowInc
        bufferStore = self.kernel["BufferStore"]
        updateCoord1 = self.edge or len(self.kernel["PackedC1IndicesX"]) > 1
        emit_coord1 = (not bufferStore) or updateCoord1
        emit_rowptr = (not self.ss.optSrdIncForRow) and bufferStore
        if emit_coord1 or emit_rowptr:
          module.addComment0("CLS look-ahead: next batch's row advance at end of this batch")
          # Reuse the canonical per-element advance helpers (emitCoord1Advance +
          # emitRowPtrAdvance) on a representative AddrCalculation instead of
          # re-implementing the coord1 / rowPtr advance inline. The look-ahead is just
          # the next batch's emitAddressSetupCode row-advance, produced from the same
          # source. Same spirit as the delayed-primer reuse of incrementToNextRow.
          addrCalc = self.ss.elementAddr[0]
        if emit_coord1:
          module.add(addrCalc.emitCoord1Advance(rowInc, self.tmpS01,
                     comment="coord1.la: coord1Vgpr += rowInc (look-ahead)",
                     scomment="rowInc look-ahead"))
        if emit_rowptr:
          # Reuse the canonical row-pointer advance (the SAME helper the per-element
          # advance uses in emitAddressSetupCode) instead of re-implementing the
          # cinRowPtr/coutRowPtrD adds inline. This also makes the look-ahead cover
          # coutRowPtrE / coutRowPtrBias / packed-C1 for free (same conditions).
          module.add(addrCalc.emitRowPtrAdvance(self.kernel, self.ss, self.tmpS01, rowInc, lookahead=True))

      clsLabel = getattr(self.ss, "_clsLoopLabel", None)
      if clsLabel is not None and (self._computeBatchesPerCLSBody() - 1 == self.batchIdx) and self.ss.elementAddr:
        if self.tdmStoreLdsBase is not None and self._computeCLSIterCount() > 1:
          # The staged offsets are the first iteration's; the next iteration starts at the last element's row plus
          # the look-ahead's row advance.
          rows = self.ss.elementAddr[len(self.batchElements) - 1].coordOffset1 + self.direct_next_rowInc
          module.add(VAddU32(dst=vgpr(self.tdmStoreLdsBase), src1=vgpr(self.tdmStoreLdsBase),
                             src0=rows * tdmStorePitch(self.kernel) * self.parentWriter.states.bpeCexternalGSU1,
                             comment="next iteration's rows of the staged tile"))
        module.add(SSubI32(dst=sgpr("CLSLoopCounter"), src0=sgpr("CLSLoopCounter"), src1=1))
        module.add(SCmpEQU32(src0=sgpr("CLSLoopCounter"), src1=0))
        # 32-bit-offset backward branch: the replay hazard protection 7bfd03f
        # can overflow simm16 ("branch size exceeds simm16"). longBranchScc0 emits a
        # getpc/setpc sequence that handles the full 32-bit distance.
        module.add(self.parentWriter.longBranchScc0(clsLabel, posNeg=-1, comment="loop while counter != 0"))
        if self.tdmStoreLdsBase is not None:
          module.add(emitTDMStoreFlush(self))
        # if not hasStaticAssignment(self.kernel):
        #   module.add(SEndpgm(comment="stop here after CLS loop"))
        self.ss._clsLoopLabel = None
    return module

  def globalStoreWait(self, elementIdx, waitCnter, vlcntTotalIssued, dscntTotalIssued, interleaveStoreVmcnt: bool):
    vlcnt = -1
    dscnt = -1
    vscnt = -1
    isSingleKernel = ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel") or isPersistent(self.kernel)
    if interleaveStoreVmcnt:
      waitLocalLoadCnt = 0
      waitLocalLoadCntStrList = []
      waitLoadCnt = 0
      waitLoadCntStrList = []
      # Calculate global loads; the TDM block reads C from LDS
      if self.tdmStoreLoadC:
        waitLocalLoadCnt += self.betaLoadIssued[elementIdx]
        waitLocalLoadCntStrList.append("%d (beta)"%self.betaLoadIssued[elementIdx])
      elif self.beta:
        waitLoadCnt += self.betaLoadIssued[elementIdx]
        waitLoadCntStrList.append("%d (beta)"%self.betaLoadIssued[elementIdx])
      if self.loadE:
        waitLoadCnt += self.eLoadIssued[elementIdx]
        waitLoadCntStrList.append("%d (load E)"%self.eLoadIssued[elementIdx])
      if self.ss.emitGateResidual and elementIdx < len(self.gateLoadIssued):
        waitLoadCnt += self.gateLoadIssued[elementIdx]
        waitLoadCntStrList.append("%d (load Gate)"%self.gateLoadIssued[elementIdx])
      # Calculate local loads
      # Only multi-DU drains bias/SAV before _emitAdd. Single-DU emits that
      # drain after the consumers, so keep its LDS loads in the ordinary
      # per-element wait accounting.
      subtileBarrierDrains = isSubtileMultiDU(self.kernel) and self.kernel.get("UseSubtileImpl") and \
        (self.parentWriter.states.useBias != DataDirection.NONE or \
         self.kernel["ProblemType"].get("UseScaleAlphaVec", 0))
      if self.parentWriter.states.useBias == DataDirection.READ and not subtileBarrierDrains \
          and not self.parentWriter._plsinFusedSkipBias(self.kernel):
        waitLocalLoadCnt += self.biasLoadIssued[elementIdx]
        waitLocalLoadCntStrList.append("%d (bias)"%self.biasLoadIssued[elementIdx])
      if (self.kernel["ProblemType"]["UseScaleAB"] == "Vector") and isSingleKernel:
        waitLocalLoadCnt += self.scaleAVecLoadIssued[elementIdx]
        waitLocalLoadCntStrList.append("%d (scaleAVec)"%self.scaleAVecLoadIssued[elementIdx])
        waitLocalLoadCnt += self.scaleBVecLoadIssued[elementIdx]
        waitLocalLoadCntStrList.append("%d (scaleBVec)"%self.scaleBVecLoadIssued[elementIdx])
      # Skip scaleAlphaVec when the cross-wave barrier drains it (multi-DU) or the
      # fused PLSIN store never loads it
      if self.kernel["ProblemType"]["UseScaleAlphaVec"] and isSingleKernel and not subtileBarrierDrains \
          and not self.parentWriter._plsinFusedSkipEpilogueMul():
        waitLocalLoadCnt += self.scaleAlphaVecLoadIssued[elementIdx]
        waitLocalLoadCntStrList.append("%d (scaleAlphaVec)"%self.scaleAlphaVecLoadIssued[elementIdx])
      # Get vlcnt and dscnt
      vlcnt = vlcntTotalIssued - waitLoadCnt
      if waitCnter[0] > 0  or vlcnt != waitCnter[0] : # Check if global load issued > 0
        if waitCnter[0] == vlcnt: # No need to wait if the global load cnt doesn't change
          vlcnt = -1
        else:
          waitCnter[0] = vlcnt
      else:
        vlcnt = -1

      dscnt = dscntTotalIssued - waitLocalLoadCnt
      if waitCnter[1] > 0 or dscnt != waitCnter[1]: # Check if local load issued > 0
        if waitCnter[1] == dscnt: # No need to wait if the local load cnt doesn't change
          dscnt = -1
        else:
          waitCnter[1] = dscnt
      else:
        dscnt = -1
      # Get vscnt
      if vlcnt != -1 and not (self.parentWriter.states.asmCaps["SeparateVscnt"] or self.parentWriter.states.asmCaps["SeparateVMcnt"]):
          if self.kernel.get("UseSubtileImpl") and not self.kernel["GroupLoadStore"]:
            vscnt = 0
          else:
            vscnt = self.storesIssued if not self.kernel["GroupLoadStore"] else 0
      if (vlcnt != -1) or (vscnt != -1) or (dscnt != -1):
        # Get comment
        comment = ""
        if vlcnt != -1:
          tmp = ""
          for cntStr in waitLoadCntStrList:
            tmp += " - %s"%cntStr
          comment = "vlcnt(%s) = %d%s"%(vlcnt, vlcntTotalIssued, tmp)
        if vscnt != -1:
          comment = comment + (" " if comment else "") + "vscnt(%s)"%(vscnt)
        if dscnt != -1:
          tmp = ""
          for cntStr in waitLocalLoadCntStrList:
            tmp += " - %s"%cntStr
          comment = comment + (" " if comment else "") + "dscnt(%d) = %d%s"%(dscnt, dscntTotalIssued, tmp)
        # if not self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":
        return SWaitCnt(dscnt=dscnt, vlcnt=vlcnt, vscnt=vscnt, comment="%s (interleaved)"%comment)
    else:
      commentList = []
      # Global read wait; the TDM block reads C from LDS
      if self.tdmStoreLoadC:
        dscnt = 0
        commentList.append("Beta")
      elif self.beta:
        vlcnt = 0
        commentList.append("Beta")
      if self.loadE:
        vlcnt = 0
        commentList.append("E")
      if self.ss.emitGateResidual:
        vlcnt = 0
        commentList.append("Gate")
      # Local read wait
      if self.parentWriter.states.useBias == DataDirection.READ \
          and not self.parentWriter._plsinFusedSkipBias(self.kernel):
        dscnt = 0
        commentList.append("Bias LDS")
      if (self.kernel["ProblemType"]["UseScaleAB"] == "Vector") and isSingleKernel:
        dscnt = 0
        commentList.append("ScaleABVec")
      if self.kernel["ProblemType"]["UseScaleAlphaVec"] and isSingleKernel \
          and not self.parentWriter._plsinFusedSkipEpilogueMul():
        dscnt = 0
        commentList.append("ScaleAlphaVec")
      if (vlcnt != -1) or (dscnt != -1):
        # Get comment
        comment = "wait for " + commentList[0]
        for c in commentList[1:]:
          comment += ", %s"%c
        return SWaitCnt(dscnt=dscnt, vlcnt=vlcnt, vscnt=vscnt, comment=comment)
    return None

  ##############################################################################
  # choose the ADD instruction for combining external C with internal C
  # used in atomic=1 case to compute expected external data
  ##############################################################################
  def _chooseAddForAtomic(self, kernel, dst, src0, src1, comment):
    module = Module("chooseAddForAtomic")
    if kernel["ProblemType"]["DataType"].isBFloat16():
      if kernel["_GlobalAccumulation"]:
        module.add(VAddF32(dst, src0, src1, comment=comment))
    elif kernel["ProblemType"]["DataType"].isHalf():
      if kernel["_GlobalAccumulation"]:
        module.add(VAddF32(dst, src0, src1, comment=comment))
      elif kernel["ProblemType"]["HighPrecisionAccumulate"]:
        # Capability-neutral mixed-precision MAC; the v_fma_mix_f32/v_mad_mix_f32
        # choice is resolved in rocisa's VMixMacF32 ctor from asmCaps.
        module.add(VMixMacF32(dst, src0, 1, src1, comment=comment))
      else:
        module.add(VAddPKF16(dst, src0, src1, comment))
    elif kernel["ProblemType"]["DataType"].isInt8x4() or kernel["ProblemType"]["DataType"].isInt8():
      # assume v_add_i32 can be used in place of v_add_f32
      # need to add saturation directive to v_add_i32 instruction to clamp integer arithmetic
      module.add(VAddI32(dst, src0, src1, comment=comment))
    elif kernel["ProblemType"]["DataType"].isSingle():
      module.add(VAddF32(dst, src0, src1, comment=comment))
    else:
       #support for double
      module.add(VAddF64(dst, src0, src1, comment=comment))

    return module

  def _emitLdsBarrierIfNeeded(self, targetModule: Module, isSingleKernel: bool):
    """Emit the LDS write barrier once per batch; idempotent via
    self.isLocalBarrierInit so repeat callers (preamble/body) are no-ops.
    """
    if isSingleKernel and (not self.isLocalBarrierInit):
      targetModule.add(SWaitCnt(dscnt=0, comment="Wait for LDS write"))
      barrier = SBarrier(comment="LDS write barrier")
      if self.kernel.get("_SeparateEpilogueLds", False):
        barrier.setMemToken(MemTokenData([self.parentWriter.states.memTokenEpilogue]))
      targetModule.add(barrier)
      self.isLocalBarrierInit = True

  def _emitElt0EpilogueLoads(self, module: Module, addrCalc: 'AddrCalculation',
                             mask, elementIdx: int, bufferOOB,
                             loadInputCode: Module, factor_gwvw: int,
                             preamble: bool = False):
    """Emit one element's epilogue LDS loads (Bias -> ScaleAlphaVec ->
    ScaleAVec/ScaleBVec, then reorder). Shared by the CLS preamble
    (preamble=True: address compute only) and the per-element loop
    (preamble=False: also ds_load). xxxLoadIssued lists are appended in the
    body only, so the preamble adds no extra entry.
    """
    addrBiasVgpr          = addrCalc.addrBiasVgpr
    addrScaleAVecVgpr     = addrCalc.addrScaleAVecVgpr
    addrScaleBVecVgpr     = addrCalc.addrScaleBVecVgpr
    addrScaleAlphaVecVgpr = addrCalc.addrScaleAlphaVecVgpr
    dataBias              = self.ss.elementDataBias[elementIdx]
    dataScaleAVec         = self.ss.elementDataScaleAVec[elementIdx]
    dataScaleBVec         = self.ss.elementDataScaleBVec[elementIdx]
    dataScaleAlphaVec     = self.ss.elementDataScaleAlphaVec[elementIdx]
    skipLoad = True if self.factorDim else False
    isSingleKernel = ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel") or isPersistent(self.kernel)

    def addEpilogueLoad(modGwvw, ldName: str, addrVecVgpr, addrVec, dataVec, loadedDataVec,
                        vecOffset, gwvw, referenceVgpr, dim, referenceDim,
                        skipLoad: bool = False, comment: str = "") -> int:
      """One vector's epilogue load: emitLdChange (address compute) always runs;
      captured `preamble` gates ONLY the ds_load (preamble=True = address only).
      """
      loadsIssued = 0
      tmpInrSgpr = self._epilogScratchSgpr(1)
      module.add(addrCalc.emitLdChange(self.kernel, self.ss, ldName, self.edge, self.beta, mask, bufferOOB, (elementIdx == 0), self.tmpVgpr, tmpInrSgpr, addrVecVgpr, addrVec, dim))
      self._epilogScratchFree(tmpInrSgpr)
      ldsAddrVgpr = referenceVgpr if (referenceVgpr and (dim == referenceDim)) else addrVecVgpr
      if dataVec not in loadedDataVec:
        # GroupLoadStore routes barrier+ds_load into `loadInputCode` so they
        # are grouped with the C input; otherwise both go into `module`.
        targetModule = loadInputCode if self.kernel["GroupLoadStore"] else module
        self._emitLdsBarrierIfNeeded(targetModule, isSingleKernel)
        if not preamble:
          modDelta = self._modTileVectorDelta(targetModule, addrCalc, ldsAddrVgpr, dim)
          if modDelta is not None:
            # The delta is taken off again right behind this load.  The further
            # loads of a batch whose vector width differs (modGwvw, below) are
            # emitted later and would read the pair part's vector.  They exist
            # for a vector along N only (its width is 1), which has no delta.
            modTileRequire(self.parentWriter, self.ss.cfg.gwvw == gwvw or skipLoad,
                           "the %s loads of a mod tile's rows are split over a batch (width %d of %d) and only the first is on the mod tile"
                           % (ldName, gwvw, self.ss.cfg.gwvw))
          targetModule.add(self.parentWriter.addLdsLoad(self.kernel["ProblemType"]["ComputeDataType"], dataVec, ldsAddrVgpr, vecOffset, gwvw, comment=comment))
          if modDelta is not None:
            targetModule.add(VSubU32(dst=vgpr(ldsAddrVgpr), src0=vgpr(ldsAddrVgpr), src1=sgpr(modDelta[0]),
                                     comment="back to the pair part's vector address"))
            self._epilogScratchFree(modDelta[1])
          loadedDataVec[dataVec] = ceil(self.kernel["ProblemType"]["ComputeDataType"].numBytes() * gwvw / 16)
          loadsIssued = ceil(self.kernel["ProblemType"]["ComputeDataType"].numBytes() * gwvw / 16)
          if (self.ss.cfg.gwvw != gwvw) and (not skipLoad):
            remain_load = self.ss.cfg.gwvw - 1
            #For below ds_read instruction do not add bias issued , because of all ds_load instructions need to be completed at the same time in this batch.
            for r in range(remain_load):
              modGwvw.add(self.parentWriter.addLdsLoad(self.kernel["ProblemType"]["ComputeDataType"], dataVec, ldsAddrVgpr, vecOffset, factor_gwvw, comment=comment))
      return loadsIssued

    modGwvwScale = []
    localReferenceVgpr = None
    if self.parentWriter.states.useBias == DataDirection.READ \
        and not self.parentWriter._plsinFusedSkipBias(self.kernel):
      modGwvwBias = Module("GwvwBias")
      self.localLoadsBiasIssued += addEpilogueLoad(modGwvwBias, 'Bias', addrBiasVgpr, self.addrBias, dataBias, self.loadedDataBias, addrCalc.biasOffset[self.factorDim], factor_gwvw, localReferenceVgpr, self.factorDim, self.factorDim, skipLoad=skipLoad, comment="load Bias")
      localReferenceVgpr = addrBiasVgpr
      modGwvwScale.append(modGwvwBias)
    if not preamble:
      self.biasLoadIssued.append(len(self.loadedDataBias) * ceil(self.kernel["ProblemType"]["ComputeDataType"].numBytes() * factor_gwvw / 16))

    if self.kernel["ProblemType"]["UseScaleAlphaVec"] and isSingleKernel \
        and not self.parentWriter._plsinFusedSkipEpilogueMul():
      modGwvwScaleAlpha = Module("GwvwScaleAlpha")
      # For multi-DU, the subtile ScaleAlphaVec epilogue load passes None as the
      # LDS reference vgpr; non-multi-DU uses localReferenceVgpr.
      savIsMultiDU = isSubtileMultiDU(self.kernel)
      if savIsMultiDU:
        savLdsRefVgpr = None if (self.kernel.get("UseSubtileImpl") and addrScaleAlphaVecVgpr is not None) else localReferenceVgpr
      else:
        savLdsRefVgpr = localReferenceVgpr
      self.loadsScaleAlphaVecIssued += addEpilogueLoad(modGwvwScaleAlpha, "ScaleAlphaVec", addrScaleAlphaVecVgpr, self.addrScaleAlphaVec, dataScaleAlphaVec, self.loadedDataScaleAlphaVec, addrCalc.scaleAlphaVecOffset[self.factorDim], factor_gwvw, savLdsRefVgpr, self.factorDim, self.factorDim, skipLoad=skipLoad, comment="load scaleAlpha")
      if localReferenceVgpr == None:
        localReferenceVgpr = addrScaleAlphaVecVgpr
      modGwvwScale.append(modGwvwScaleAlpha)
    if not preamble:
      self.scaleAlphaVecLoadIssued.append(len(self.loadedDataScaleAlphaVec) if self.factorDim else len(self.loadedDataScaleAlphaVec) * ceil(self.kernel["ProblemType"]["ComputeDataType"].numBytes() * factor_gwvw / 16))

    if (self.kernel["ProblemType"]["UseScaleAB"] == "Vector") and isSingleKernel:
      modGwvwScaleA = Module("GwvwScaleA")
      modGwvwScaleB = Module("GwvwScaleB")
      self.loadsScaleAVecIssued += addEpilogueLoad(modGwvwScaleA, "ScaleAVec", addrScaleAVecVgpr, self.addrScaleAVec, dataScaleAVec, self.loadedDataScaleAVec, addrCalc.scaleAVecOffset, self.ss.cfg.gwvw, localReferenceVgpr, 0, self.factorDim, comment="load scaleA")
      self.loadsScaleBVecIssued += addEpilogueLoad(modGwvwScaleB, "ScaleBVec", addrScaleBVecVgpr, self.addrScaleBVec, dataScaleBVec, self.loadedDataScaleBVec, addrCalc.scaleBVecOffset, 1, localReferenceVgpr, 1, self.factorDim, skipLoad=True, comment="load scaleB")
      if localReferenceVgpr == None:
        localReferenceVgpr = addrScaleAVecVgpr if self.factorDim == 0 else addrScaleBVecVgpr
      modGwvwScale.append(modGwvwScaleA)
      modGwvwScale.append(modGwvwScaleB)
    if not preamble:
      self.scaleAVecLoadIssued.append(len(self.loadedDataScaleAVec) * ceil(self.kernel["ProblemType"]["ComputeDataType"].numBytes() * self.ss.cfg.gwvw / 16))
      self.scaleBVecLoadIssued.append(len(self.loadedDataScaleBVec))

    # Reorder scale
    length = 0
    for mod in modGwvwScale:
      length = max(length, len(mod.items()))

    for index in range(0, length):
      for mod in modGwvwScale:
        if len(mod.items()) > index:
          module.add(mod.items()[index])

  def _emitElt0LdsPreambleBeforeBanner(self, module: Module, bufferOOB,
                                       loadInputCode: Module, factor_gwvw: int):
    """CompactLoopStore preamble (batch 0): hoist elt-0 LDS setup out of the
    per-element loop so the CLS countdown loop need not re-emit it each iter. The
    body dedups via state flags (ss.singleCol*AddrUpdated, isLocalBarrierInit).
    Per-section gating (addr compute only if optSingleColVgpr; D scaleToBpe /
    sgpr-offset init / MSB prewarm NonEdge-only) is documented inline below.
    """
    elementIdx = 0
    addrCalc: AddrCalculation = self.ss.elementAddr[elementIdx]
    addrBiasVgpr          = addrCalc.addrBiasVgpr
    addrCVgpr             = addrCalc.addrCVgpr
    addrDVgpr             = addrCalc.addrDVgpr
    addrScaleAlphaVecVgpr = addrCalc.addrScaleAlphaVecVgpr
    addrScaleAVecVgpr     = addrCalc.addrScaleAVecVgpr
    addrScaleBVecVgpr     = addrCalc.addrScaleBVecVgpr
    mask                  = self.ss.elementMask[elementIdx]
    bufferOOB             = None

    isSingleKernel = ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or \
                      self.kernel["GlobalSplitUAlgorithm"] == "MultipleBufferSingleKernel") or \
                     isPersistent(self.kernel)

    # emitAddressSetupCode for elt 0 is safe: coordOffset0=0 and rowInc=0, so it
    # only emits the (d1,vc1,d0,vc0) comment + sets coord0Vgpr state -- no real
    # instructions. The body re-runs it for elt 0 (just re-emits the comment).
    tmpInrSgpr = self._epilogScratchSgpr(1)
    module.add(addrCalc.emitAddressSetupCode(self.kernel, self.tPB, self.ss, self.tmpVgpr, \
        tmpInrSgpr, self.edge, self.beta, self.atomic, elementIdx, addrDVgpr))
    self._epilogScratchFree(tmpInrSgpr)

    # elt-0 epilogue hoist: optSingleColVgpr -> hoist the address compute
    # (preamble=True; body folds it via ss.singleCol*AddrUpdated). Else (Edge /
    # non-optSingleCol) -> hoist only the LDS barrier.
    if self.ss.optSingleColVgpr:
      self._emitElt0EpilogueLoads(module, addrCalc, mask, elementIdx, bufferOOB,
                                   loadInputCode, factor_gwvw,
                                   True)
    else:
      targetModule = loadInputCode if self.kernel["GroupLoadStore"] else module
      self._emitLdsBarrierIfNeeded(targetModule, isSingleKernel)

    # D scaleToBpe -- NonEdge only (Edge has its own per-elt path that is not
    # safe to hoist).
    if not self.edge:
      tmpInrSgpr = self._epilogScratchSgpr(1)
      if self.kernel["GlobalSplitU"] == 1 or (self.kernel["GlobalSplitUAlgorithm"] != "MultipleBufferSingleKernel"):
        module.add(addrCalc.emitLdChange(self.kernel, self.ss, 'D', self.edge, self.beta, \
            mask, bufferOOB, True, self.tmpVgpr, tmpInrSgpr, addrDVgpr, self.addrD, 0))
      if self.beta:
        module.add(addrCalc.emitLdChange(self.kernel, self.ss, 'C', self.edge, self.beta, \
            mask, bufferOOB, True, self.tmpVgpr, tmpInrSgpr, addrCVgpr, self.addrC, 0))
      self._epilogScratchFree(tmpInrSgpr)

    # Primer SGPRs for delayed incrementToNextRow (NonEdge / optSrdIncForRow).
    module.add(SMovB32(dst=sgpr(self.tmpS01),   src=0, comment="Init sgpr offset"))
    module.add(SMovB32(dst=sgpr(self.tmpS01+1), src=0, comment="Init sgpr offset"))
    if self.ss.emitGateResidual:
      module.add(SMovB32(dst=sgpr("CLSGateRowInc"), src=0, comment="Init Gate CLS row offset"))
    if self.kernel["CompactLoopStore"] and self.kernel["ProblemType"]["UseE"] and not self.kernel["ProblemType"]["Gradient"]:
      module.add(SMovB32(dst=sgpr("CLSERowInc"), src=0, comment="Init E CLS row offset"))
    if self.storeRemap and self.kernel["CompactLoopStore"]:
      # Batch 0 checks out; later batches reuse parentWriter.compactLoopStoreVgpr.
      self.CompactLoopStoreVgpr = self.parentWriter.vgprPool.checkOut(1, tag="CompactLoopStoreVgpr_tmpVgpr")
      self.parentWriter.compactLoopStoreVgpr = self.CompactLoopStoreVgpr
      module.add(VMovB32(dst=vgpr(self.CompactLoopStoreVgpr),   src=0, comment="Init vgpr offset"))
      # module.add(VMovB32(dst=vgpr(self.tmpVgpr+1), src=0, comment="Init vgpr offset"))

    # Prewarm VGPR MSB bank -- NonEdge only. Forces the upper-bank toggle
    # for the upcoming ds_load to settle ahead of time so the loop body
    # avoids a stall on first use.
    prewarmVgpr = None
    if self.parentWriter.states.useBias == DataDirection.READ and addrBiasVgpr is not None:
      prewarmVgpr = addrBiasVgpr
    elif self.kernel["ProblemType"]["UseScaleAlphaVec"] and addrScaleAlphaVecVgpr is not None:
      prewarmVgpr = addrScaleAlphaVecVgpr
    elif (self.kernel["ProblemType"]["UseScaleAB"] == "Vector") and addrScaleAVecVgpr is not None:
      prewarmVgpr = addrScaleAVecVgpr
    if prewarmVgpr is not None:
      module.add(VMovB32(dst=vgpr(prewarmVgpr), src=vgpr(prewarmVgpr),
                          comment="prewarm VGPR MSB bank for upcoming ds_load"))

  def _lookaheadRowInc(self, elementIdx: int) -> int:
    """CompactLoopStore look-ahead: the rowInc that the NEXT EMITTING elt's
    s_add will consume, so this elt's delayed AFTER-primer can encode it
    (removes the off-by-one in the CLS primer chain). Forward-scan from
    elementIdx+1 for the first elt with rowInc != 0; if none remain in this
    batch, fall through to self.inter_iter_rowInc (the cross-batch advance,
    precomputed by KernelWriterAssembly; 0 on the last batch). Returns 0 when
    there is no override (non-CLS, no elementAddr, or no further advance).
    """
    if not (self.kernel["CompactLoopStore"] and self.ss.elementAddr):
      return 0
    for _j in range(elementIdx + 1, len(self.batchElements)):
      _ri = self.ss.elementAddr[_j].rowInc
      if _ri != 0:
        return _ri
    return self.inter_iter_rowInc

  def _epilogScratchSgpr(self, n: int = 1):
    """Scratch sgpr for epilogue address math.
    CLS: extra pool sgpr so the primer in tmpS01 is not clobbered. Non-CLS: reuse tmpSgpr.
    """
    if self.kernel["CompactLoopStore"]:
      return self.parentWriter.sgprPool.checkOutAligned(n, 1)
    return self.tmpSgpr

  def _epilogScratchFree(self, sgprIdx):
    """Release scratch from _epilogScratchSgpr (no-op when non-CLS reused tmpSgpr)."""
    if self.kernel["CompactLoopStore"]:
      self.parentWriter.sgprPool.checkIn(sgprIdx)

  def _subtileDeferRow(self, addrCalc):
    """Drop this element's row advance: the row rides in the store's soffset.

    Returns True when the caller must not emit ``incrementToNextRow``. Nothing
    is carried between elements -- each store recovers its own row from its
    coordinates in _subtileStoreSoffset -- so there is no state here to keep in
    step with the order the stores end up being emitted in.
    """
    return self._subtileAbsRowAddr

  def _subtileStoreSoffset(self, module, addrCalc):
    """Address this store's row through soffset instead of the SrdD cursor.

    SrdD is one cursor that the whole store walks, advanced by a relative
    ``s_add_u32 s[SrdD], s[SrdD], stride`` once per row group. That makes a
    store's address a function of how many stores ran before it, so the drain
    can be spread out but never reordered -- which is what disabled the
    last-partition weave, and what stands between a partition's store and its
    own last k-subiter.

    The row is uniform, so it fits soffset, which every one of these stores
    leaves at 0. Recomputing it per store costs one s_mul against the row
    increment's s_add/s_addc, and makes each store independent of the rest.

    Returns the soffset operand, and the scratch to release once the store is
    emitted (None when the caller should keep the cursor behaviour).
    """
    if not self._subtileAbsRowAddr or not self.ss.optSrdIncForRow:
      return 0, None
    # The element's own row, not a count of the rows walked to reach it. A
    # running counter is only correct while the stores run in the order the
    # counter was accumulated in, which is the one thing absolute addressing
    # exists to allow us to break: reordering the drain leaves the count -- and
    # so every store after the move -- on the wrong row. coordOffset1 comes from
    # the element's coordinates, so it holds under any order.
    #
    # Off the optSrdIncForRow path the row is already folded into the address
    # vgpr, and adding it here as well would count it twice.
    rows = addrCalc.coordOffset1
    if not rows:
      return 0, None
    packedC1 = self.kernel["PackedC1IndicesX"]
    strideD1J = "StrideD%s" % self.parentWriter.states.indexChars[packedC1[0]]
    bpe = self.parentWriter.states.bpeCexternal
    sOff = self._epilogScratchSgpr(1)
    module.add(SMulI32(dst=sgpr(sOff), src0=sgpr(strideD1J), src1=rows * bpe,
                       comment=f"absolute D row offset ({rows} rows), not a cursor advance"))
    return sgpr(sOff), sOff

  def _prolog(self, module: Module):
    module.addComment0("optSingleColVgpr=%u optSharedColVgpr=%u optSGPRUsage=%s optSrdIncForRow=%u factorDim=%u" % \
              (self.ss.optSingleColVgpr, self.ss.optSharedColVgpr, self.ss.optSGPRUsage, self.ss.optSrdIncForRow, self.factorDim))

    if self.kernel["StoreSyncOpt"]:
      self._storeSyncOpt(module)

    # comment tt1, tt0, vc1, vc0
    # tt = thread tile, vc=vector component
    commentStr = "Global Write%s%s Batch #%u (d1,d0,vc1,vc0) =\n   " \
        % (" Beta" if self.beta else "", " Edge" if self.edge else "", self.batchIdx)

    commentStr = ''.join([commentStr] \
                            + ["(%u,%u,%u,%u:vw%u%s)%s" % \
                               (element[0], element[1], element[2], element[3], self.gwvw,
                               ":vaw:%u"%self.atomicW if self.atomic else "",
                               "" if idx == len(self.batchElements) -1 else "; ")
                               for idx, element in enumerate(self.batchElements)])
    # Populate ss.elementAddr before the CLS preamble.
    alignFirstSumIdx = self._alignFirstSumIdxForPackedAlpha()
    if self.kernel["_GlobalAccumulation"] != "MultipleBufferSingleKernel":
      self.ss.setupStoreElementsForBatch(self.kernel, self.gwvw, self.batchElements, self.batchElementSgprs, isOptNLL=False, factorDim=self.factorDim, alignFirstSumIdx=alignFirstSumIdx)
    else:
      self.ss.setupStoreElementsForBatch(self.kernel, self.gwvw, self.batchElements, self.batchElementSgprs, isOptNLL=True, factorDim=self.factorDim, alignFirstSumIdx=alignFirstSumIdx)

    self.localLoadsBiasIssued = 0
    self.storesIssued    = 0
    self.loadsBetaIssued   = 0
    self.loadsEIssued      = 0
    self.loadsGateIssued   = 0
    self.loadsScaleAVecIssued = 0
    self.loadsScaleBVecIssued = 0
    self.loadsScaleAlphaVecIssued     = 0

    ########################################
    # calculate addr and masks
    # On input, coord0 and coord1 are VGPRs computed in the pre-batch code, based
    # on the thread and tid number.  These are ELEMENT offsets from start of tensor C
    # for the top-left corner this thread will write.  These are not changed
    # across all the store loop iters.
    if self.debugConfig["ConservativeWaitCnt"] & 0x10:
      module.add(SBarrier(comment="debug"))
      module.add(SWaitCnt(vlcnt=0, vscnt=0, comment="ConservativeWaitCnt"))
      module.add(SBarrier(comment="debug"))

    if not self.edge and self.debugConfig["ForceEdgeStores"] >= 2:
      module.add(self.parentWriter.getBomb()) # should not get here
    if self.edge and self.debugConfig["AssertNoEdge"]:
      module.add(self.parentWriter.getBomb()) # should not get here

    ########################################
    # rC *= alpha
    if self.kernel["InterleaveAlpha"] != 1 and self.applyAlpha and self.parentWriter.alphaBeforeLoadC:
      module.addComment1("rC *= alpha batchElements=%s"%self.batchElements)
      if self.codeMulAlpha is None:
        elementIdx = 0
        while elementIdx < len(self.batchElements):
          isEnd = (elementIdx == len(self.batchElements) - 1)
          if not isEnd and (self.ss.elementSumIdx[elementIdx] + 1 == self.ss.elementSumIdx[elementIdx + 1]) and (self.ss.elementSumIdx[elementIdx] % 2 == 0):
            module.add(self._applyAlpha(self.kernel, self.gwvw, self.ss.elementSumIdx, elementIdx, self.tmpS01, usePK=True))
            elementIdx += 2
          else:
            module.add(self._applyAlpha(self.kernel, self.gwvw, self.ss.elementSumIdx, elementIdx, self.tmpS01))
            elementIdx += 1
      else:
          regsPerScalar = self.parentWriter.states.bpeCinternal // self.parentWriter.states.bpr # register per scalar
          for elementIdx in range(len(self.batchElements)):
            for vi in range(self.gwvw):
              rh = replaceHolder(self.codeMulAlpha.popFirstItem(), self.ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi)
              if (self.kernel["GlobalSplitU"] == 1) and (self.kernel["ProblemType"]["ComputeDataType"].isSingle() and self.kernel["ProblemType"]["DataType"].isInt8()):
                srcRegName = rh.getParams()[2].getCompleteRegName()
                module.add(VCvtI32toF32(dst=vgpr(srcRegName), src=vgpr(srcRegName), comment="Convert MI out reg to fp32"))
              # epilogue [G] acc->arch resolve-then-flip (LB-1): the Holder is
              # resolved above by replaceHolder on the rocisa inst (leaf-blind
              # dynamic_cast), so lower the *resolved* inst to a LogicalLeaf here.
              # maybe_logical_leaf is a no-op off region/gfx1250/trial; gated off
              # subtile (which emits pure rocisa via str()).
              if not self.kernel["UseSubtileImpl"]:
                with logical_region("epilogueMulAlpha"):
                  rh = maybe_logical_leaf(rh)
              module.add(rh)


    loadInputCode    = Module("loadInputCode")

    self.betaLoadIssued = []
    self.eLoadIssued = []
    self.gateLoadIssued = []
    self.biasLoadIssued = []
    self.scaleAVecLoadIssued = []
    self.scaleBVecLoadIssued = []
    self.scaleAlphaVecLoadIssued = []

    self.loadedDataBeta = {}
    self.loadedDataE = {}
    self.loadedDataGate = {}
    self.loadedDataBias = {}
    self.loadedDataScaleAVec = {}
    self.loadedDataScaleBVec = {}
    self.loadedDataScaleAlphaVec = {}

    #when factorDim = 1 the bias's gwvw is alwasy be 1.
    factor_gwvw = 1 if self.factorDim else self.ss.cfg.gwvw

    if self.tdmStoreLdsBase is not None and self.batchIdx == 0:
      module.add(emitTDMStoreSetup(self))
      if self.tdmStoreLoadC:
        module.add(emitTDMStoreLoadC(self))
    # CompactLoopStore CLS header (batch 0 only): preamble + sgpr setup + CLS
    # label + M0 assignment + M0 step. Wrapped in `if CompactLoopStore` as a
    # unit so non-CLS .s emits ONLY the original module.addComment2(commentStr)
    # in the else branch (matches baseline)
    if self.kernel["CompactLoopStore"] and self.batchIdx == 0:
      self._emitElt0LdsPreambleBeforeBanner(module, None, #bufferOOB,
                                             loadInputCode,
                                             factor_gwvw)

      module.add(SMovB32(dst=sgpr("CLSm0Base"), src=hex(0x0), comment="CLS M0 base = 0"))
      module.add(SMovB32(dst=sgpr("CLSLoopCounter"), src=hex(self._computeCLSIterCount()), comment="CLS loop iter count"))
      # trace layout (batch count / body elements / acc length).
      module.addComment0("batchnum=%u len(self.batchElements)=%u totalAccRegs=%u" % (self.numBatches, len(self.batchElements), getAccToArchLen(self.kernel)))
      # which cap bounds NEPB (VGPR vs SGPR vs NEPBS).
      module.addComment0("vgprAllowedNEPB=%s sgprLimNEPB=%s NEPBS=%s numVgprsPerElement=%s gwvw=%u (vgprAllowedNEPB = numVgprAvailable // numVgprsPerElement)" % (
          str(getattr(self.ss.cfg, "VgprAllowedNEPB", "?")),
          str(getattr(self.ss.cfg, "numElementsPerBatchLimitedBySgprs", "?")),
          str(self.kernel["NumElementsPerBatchStore"]),
          str(self.ss.numVgprsPerElement), self.gwvw))
      module.addComment2(commentStr)
      self.ss._clsLoopLabel = Label(self.parentWriter.labels.getNameInc("CLS"), "")
      module.add(self.ss._clsLoopLabel)
      # This overwrites the prologue's m0 for the rest of the kernel and never
      # restores it. CompactLoopStore is gated on HasMovRelsD2B32 (gfx1250), where
      # m0 no longer bounds DS addressing, so the epilogue's bias / scaleAlphaVec
      # ds_load inside this loop body are unaffected.
      module.add(SMovB32(dst=mgpr(0), src=sgpr("CLSm0Base"),
          comment="CLS M0[9:0] = acc src offset for v_movrelsd_2_b32"))
      # M0 step from computeCLSLayout (src VGPR stride of the CLS iter dim).
      _, _, cls_m0_step = self._computeCLSLayout()
      module.add(SAddU32(dst=sgpr("CLSm0Base"), src0=sgpr("CLSm0Base"), src1=cls_m0_step,
                         comment="CLS M0 step (src coef of CLS iter dim)"))
    else:
      module.addComment2(commentStr)

    module.addComment1("calc coords, apply mask, and issue loads (if necessary)")

    if self.kernel["BufferStore"] and (self.edge or (self.kernel["NumWaveSplitK"] > 1)):
      bufferOOB = self.tmpVgpr + self.tmpVgprSize - 1
      module.add(VMovB32(dst=vgpr(bufferOOB), src="BufferOOB"))
    else:
      bufferOOB = None

    for elementIdx, element in enumerate(self.batchElements):
      addrCalc: AddrCalculation = self.ss.elementAddr[elementIdx]
      addrCVgpr    = addrCalc.addrCVgpr
      addrDVgpr    = addrCalc.addrDVgpr
      addrEVgpr    = addrCalc.addrEVgpr
      addrBiasVgpr = addrCalc.addrBiasVgpr
      addrScaleAVecVgpr = addrCalc.addrScaleAVecVgpr
      addrScaleBVecVgpr = addrCalc.addrScaleBVecVgpr
      addrScaleAlphaVecVgpr = addrCalc.addrScaleAlphaVecVgpr
      data     = self.ss.elementData[elementIdx]
      dataBeta = self.ss.elementData[elementIdx]
      dataE    = self.ss.elementDataE[elementIdx]
      dataGate = self.ss.elementDataGate[elementIdx] if self.ss.emitGateResidual else 0
      dataBias = self.ss.elementDataBias[elementIdx]
      dataScaleAVec = self.ss.elementDataScaleAVec[elementIdx]
      dataScaleBVec = self.ss.elementDataScaleBVec[elementIdx]
      dataScaleAlphaVec = self.ss.elementDataScaleAlphaVec[elementIdx]
      mask     = self.ss.elementMask[elementIdx]
      vc0 = element[3]
      sumIdxGSUSYNC = self.ss.elementSumIdx[elementIdx]

      # CompactLoopStore look-ahead override: this elt's delayed AFTER-primer
      # encodes the NEXT EMITTING elt's rowInc (see _lookaheadRowInc).
      _emitOverrideRows = self._lookaheadRowInc(elementIdx)

      tmpInrSgpr = self._epilogScratchSgpr(1)
      _skipCrossBatchAdv = (self.kernel["CompactLoopStore"] and elementIdx == 0 and self.batchIdx > 0)
      module.add(addrCalc.emitAddressSetupCode(self.kernel, self.tPB, self.ss, self.tmpVgpr, tmpInrSgpr, self.edge, self.beta, self.atomic, elementIdx, addrDVgpr,
                                               skipCrossBatchAdvance=_skipCrossBatchAdv))
      self._epilogScratchFree(tmpInrSgpr)

      if self.edge:
        tmpInrSgpr = self._epilogScratchSgpr(2)
        module.add(addrCalc.edgeProtectCode(self.kernel, self.edge, self.beta, self.atomic, mask, tmpInrSgpr))
        self._epilogScratchFree(tmpInrSgpr)
        if self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":
          module.addComment1("edge Protect")
      # create code Module to push mov vgpr,acc instructions
      if self.tdmStoreLoadC:
        if dataBeta not in self.loadedDataBeta:
          (loadInputCode if self.kernel["GroupLoadStore"] else module).add(emitTDMStoreLoadCElement(self, addrCalc, data, vc0))
          self.loadedDataBeta[dataBeta] = ceil(self.kernel["ProblemType"]["DestDataType"].numBytes() * self.ss.cfg.gwvw / 16)
          self.loadsBetaIssued += ceil(self.kernel["ProblemType"]["DestDataType"].numBytes() * self.gwvw / 16)
      elif self.beta:
        tmpInrSgpr = self._epilogScratchSgpr(1)
        module.add(addrCalc.emitLdChange(self.kernel, self.ss, 'C', self.edge, self.beta, mask, bufferOOB, (elementIdx == 0), self.tmpVgpr, tmpInrSgpr, addrCVgpr, self.addrC, 0))
        self._epilogScratchFree(tmpInrSgpr)
        if dataBeta not in self.loadedDataBeta:
          # In the UseSubtileImpl NonEdge path the workgroup-level edge check is relaxed
          # (subtile-aligned remainder is allowed into NonEdge), so individual waves may
          # own rows/columns beyond the valid output region.  Gate each C load by writing
          # SrdC+2 (num_records): BufferOOB → normal load, 0 → hardware returns zero.
          #
          # element loop is N(d1)-outer / M(d0)-inner.
          # d1 (N) check: emitted once per d1 group — sets SrdC+2 = BufferOOB if N valid, else 0.
          # d0 (M) check: emitted per element — overwrites SrdC+2 = SrdC+2 if M valid, else 0.
          #   (AND semantics: SrdC+2 = BufferOOB only when both M and N are valid.)
          # d0 is monotone within each d1 group: once OOB, remaining d0s are also OOB.
          mGuardSgpr = self.parentWriter.states.subtileM32ValidBlocksSgpr
          nGuardSgpr = self.parentWriter.states.subtileN16ValidBlocksSgpr
          if not self.edge and (mGuardSgpr is not None or nGuardSgpr is not None):
            d1, d0 = element[0], element[1]
            # N guard: emit once per d1 group.
            if nGuardSgpr is not None and d1 != self._subtileCloadPrevD1:
              d1Cmp = d1 * 16 if self.parentWriter.states.storeAlign8 else d1
              module.add(_scmpGtU32(self.parentWriter, sgpr("SubtileNGuard"), d1Cmp,
                                    comment="subtile C load: clamped > %d?" % d1Cmp))
              module.add(SCSelectB32(dst=sgpr("SrdC+2"), src0="BufferOOB", src1=0,
                                     comment="SrdC+2 = BufferOOB if N valid, else 0"))
              self._subtileCloadPrevD1 = d1
            # M guard: emit per element, AND into SrdC+2.
            if mGuardSgpr is not None:
              module.add(_scmpGtU32(self.parentWriter, sgpr("SubtileMGuard"), d0,
                                    comment="subtile C load: numMBlocks > d0=%d?" % d0))
              if nGuardSgpr is not None:
                module.add(SCSelectB32(dst=sgpr("SrdC+2"), src0=sgpr("SrdC+2"), src1=0,
                                       comment="SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)"))
              else:
                module.add(SCSelectB32(dst=sgpr("SrdC+2"), src0="BufferOOB", src1=0,
                                       comment="SrdC+2 = BufferOOB if M valid, else 0"))
          # Pass `elementIdx` so the readInput's incrementToNextRow gate can
          # open the CompactLoopStore chain-seed emit for elt-0. Pass
          # `overrideAfterPrimerRows=_emitOverrideRows` so the AFTER-primer
          # encodes the NEXT EMITTING elt's rowInc (look-ahead). Non-CLS:
          # `elementIdx` is unused and `_emitOverrideRows`==0 means no override.
          if self.kernel["GroupLoadStore"]:
            loadInputCode.add(self._readCSlot(addrCalc, vc0, data, addrCVgpr, elementIdx, _emitOverrideRows))
          else:
            module.add(self._maskSubtileCLoad(
              self._readCSlot(addrCalc, vc0, data, addrCVgpr, elementIdx, _emitOverrideRows), element))
          self.loadedDataBeta[dataBeta] = ceil(self.kernel["ProblemType"]["DestDataType"].numBytes() * self.ss.cfg.gwvw / 16)
          self.loadsBetaIssued += ceil(self.kernel["ProblemType"]["DestDataType"].numBytes() * self.gwvw / 16)
      self.betaLoadIssued.append(len(self.loadedDataBeta) * ceil(self.kernel["ProblemType"]["DestDataType"].numBytes() * self.ss.cfg.gwvw / 16))

      if (self.kernel["ProblemType"]["UseE"] and self.kernel["ProblemType"]["Gradient"] and self.kernel["ProblemType"]["ActivationType"] != 'none') and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
        tmpInrSgpr = self._epilogScratchSgpr(1)
        module.add(addrCalc.emitLdChange(self.kernel, self.ss, 'E', self.edge, self.beta, mask, bufferOOB, (elementIdx == 0), self.tmpVgpr, tmpInrSgpr, addrEVgpr, self.addrE, 0))
        self._epilogScratchFree(tmpInrSgpr)
        if dataE not in self.loadedDataE:
          loadOffset = int((self.kernel["ProblemType"]["ComputeDataType"].numRegisters() - self.kernel["ProblemType"]["DataTypeE"].numRegisters()) * self.ss.cfg.gwvw)
          if self.kernel["GroupLoadStore"]:
            loadInputCode.add(self.parentWriter.readInput(self.kernel, self.ss, 'E', self.kernel["ProblemType"]["DataTypeE"], addrCalc, vc0, dataE + loadOffset, self.gwvw, addrEVgpr, self.tmpS01))
          else:
            module.add(self.parentWriter.readInput(self.kernel, self.ss, 'E', self.kernel["ProblemType"]["DataTypeE"], addrCalc, vc0, dataE + loadOffset, self.gwvw, addrEVgpr, self.tmpS01))
          self.loadedDataE[dataE] = ceil(self.kernel["ProblemType"]["DataTypeE"].numBytes() * self.ss.cfg.gwvw / 16)
          self.loadsEIssued += ceil(self.kernel["ProblemType"]["DataTypeE"].numBytes() * self.gwvw / 16)
        self.loadE = True
      else:
        self.loadE = False
      self.eLoadIssued.append(len(self.loadedDataE) * ceil(self.kernel["ProblemType"]["DataTypeE"].numBytes() * self.ss.cfg.gwvw / 16))

      # Per-element epilogue LDS loads (same helper the CLS preamble used for
      # elt 0); if the preamble already loaded it, the ds_load is skipped here.
      self._emitElt0EpilogueLoads(module, addrCalc, mask, elementIdx, bufferOOB,
                                   loadInputCode, factor_gwvw,
                                   False)
      tmpInrSgpr = self._epilogScratchSgpr(1)
      if (self.kernel["ProblemType"]["UseE"] and not self.kernel["ProblemType"]["Gradient"]) and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
        module.add(addrCalc.emitLdChange(self.kernel, self.ss, 'E', self.edge, self.beta, mask, bufferOOB, (elementIdx == len(self.batchElements) - 1), self.tmpVgpr, tmpInrSgpr, addrEVgpr, self.addrE, 0))
      if self.storeBiasD == 1:
        module.add(addrCalc.emitLdChange(self.kernel, self.ss, 'Bias', self.edge, self.beta, mask, bufferOOB, (elementIdx == len(self.batchElements) - 1), self.tmpVgpr, tmpInrSgpr, addrBiasVgpr, self.addrBias, self.factorDim))

      if self.ss.emitGateResidual and \
         (self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1 or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel"):
        _gateList = self.kernel["ProblemType"].get("GateResidualDataTypeList", [])
        _destDtype = self.kernel["ProblemType"]["DestDataType"]
        if not _gateList:
          _prologLoadDtype = self.kernel["ProblemType"]["DestDataType"]
        elif len(_gateList) == 1:
          _prologLoadDtype = _gateList[0]
        else:
          _prologLoadDtype = _destDtype if _destDtype in _gateList else _gateList[0]

        _multiDtypeGate = (_gateList and len(_gateList) > 1)

        addrGateVgpr = addrCalc.addrGateVgpr if addrCalc.addrGateVgpr != None else addrDVgpr
        if not _multiDtypeGate and not self.ss.optSingleColVgpr:
          module.add(addrCalc.emitLdChange(
              self.kernel, self.ss, 'Gate', self.edge, self.beta, mask, bufferOOB,
              (elementIdx == 0), self.tmpVgpr, tmpInrSgpr, addrGateVgpr, self.addrD, 0))
        if dataGate not in self.loadedDataGate:
          if self.ss.optSingleColVgpr:
            # Opt path: hoisted out of the per-element prolog loop.
            pass
          elif not _multiDtypeGate:
            # no-opt single-dtype: unconditional load.
            _glTgt = loadInputCode if self.kernel["GroupLoadStore"] else module
            gateLoadMod = self.parentWriter.readInput(
                self.kernel, self.ss, 'Gate',
                _prologLoadDtype,
                addrCalc, vc0, dataGate, self.gwvw, addrGateVgpr, self.tmpS01, elementIdx, self.batchIdx,
                overrideAfterPrimerRows=_emitOverrideRows)
            _glTgt.add(gateLoadMod)
          else:
            # no-opt (edge) multi-dtype: per-dtype dispatcher per element (gate
            # borrows D's per-element addr, so it must stay interleaved here).
            # all using this element's fresh mask. The dispatcher tail-branches
            # to a common "GateLoad_End" label per element.
            labels = self.parentWriter.labels
            gateLoadEndLabel = Label(
                labels.getNameInc("GateLoad_End_%u"%elementIdx), "")
            gateLoadTypeLabels = [
                Label(labels.getNameInc(
                    "GateLoad_%s_%u"%(g.toNameAbbrev(), elementIdx)), "")
                for g in _gateList]
            gateLoadTypeLabels.append(gateLoadEndLabel)

            # Snapshot mutables we'll restore after the dispatcher chain.
            _savedBpeGate = self.parentWriter.states.bpeGate
            _savedGlobalOffsetGate = addrCalc.globalOffsetGate

            for i, nextLabel in enumerate(gateLoadTypeLabels[1:]):
              typeValue = _gateList[i].value
              gDtype = _gateList[i]
              module.add(gateLoadTypeLabels[i])
              module.add(self.parentWriter.getSCMPKInstruction(
                  "LGU32", "GateType", typeValue,
                  comment="GateType != %u"%typeValue))
              module.add(SCBranchSCC1(nextLabel.getLabelName(),
                                      "Branch if true (try next gate dtype)"))
              # per-dtype bpe. no-opt path only (opt is handled by the hoisted phase),
              # so gate uses per-element runtime addr -> globalOffsetGate fixed 0.
              perBranchBpe = int(self.parentWriter.states.bpr * gDtype.numRegisters())
              perBranchBpe = max(1, perBranchBpe)
              self.parentWriter.states.bpeGate = perBranchBpe
              addrCalc.globalOffsetGate = 0
              # Force fresh per-dtype gate address setup.
              self.ss.singleColGateAddrUpdated = False
              module.add(addrCalc.emitLdChange(
                  self.kernel, self.ss, 'Gate', self.edge, self.beta, mask, bufferOOB,
                  (elementIdx == 0), self.tmpVgpr, tmpInrSgpr, addrGateVgpr, self.addrD, 0))
              module.add(self.parentWriter.readInput(
                  self.kernel, self.ss, 'Gate', gDtype,
                  addrCalc, vc0, dataGate, self.gwvw, addrGateVgpr, self.tmpS01, elementIdx, self.batchIdx,
                  overrideAfterPrimerRows=_emitOverrideRows))
              # Restore bpe/offset for the next branch in this elem.
              self.parentWriter.states.bpeGate = _savedBpeGate
              addrCalc.globalOffsetGate = _savedGlobalOffsetGate
              module.add(SBranch(labelName=gateLoadEndLabel.getLabelName(),
                                 comment="Branch to GateLoad end"))
            module.add(gateLoadEndLabel)
          gateBytes = ceil(_prologLoadDtype.numBytes() * self.ss.cfg.gwvw / 16)
          self.loadedDataGate[dataGate] = gateBytes
          self.loadsGateIssued += gateBytes
        self.gateLoadIssued.append(len(self.loadedDataGate) * ceil(_prologLoadDtype.numBytes() * self.ss.cfg.gwvw / 16))
      else:
        self.gateLoadIssued.append(0)

      # A TDM block stages D in LDS, so only an output beyond C and D still reads the D buffer address.
      dAddressUnread = self.tdmStoreLdsBase is not None and not hasEpilogueSideEffects(self.kernel["ProblemType"])
      if not dAddressUnread and (self.kernel["GlobalSplitU"] == 1 or (self.kernel["_GlobalAccumulation"] != "MultipleBufferSingleKernel")): # "SingleBuffer" or "MultipleBuffer"
        module.add(addrCalc.emitLdChange(self.kernel, self.ss, 'D', self.edge, self.beta, mask, bufferOOB, (elementIdx == len(self.batchElements) - 1), self.tmpVgpr, tmpInrSgpr, addrDVgpr, self.addrD, 0))
      if self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":
        module.add(addrCalc.emitLdChange(self.kernel, self.ss, 'TD', self.edge, self.beta, mask, bufferOOB, (elementIdx == len(self.batchElements) - 1), self.tmpVgpr, tmpInrSgpr, addrCalc.addrGSUSyncVgprs, self.addrD, 0))
      self._epilogScratchFree(tmpInrSgpr)
      if self.atomic and (not self.parentWriter.states.useAtomicAdd) \
         and (not self.parentWriter.states.useAtomicPkAddBF16):
        # load c into data+1 because of CAS structure
        # TODO - Fix for double here, would need bigger load
        # FIXME
        # gwvw is the number of elements in the batch
        # iterate over number of atomic operations to perform, each of width atomicW
        for avi in range(self.gwvw // self.atomicW):
          dataV = self.ss.elementData[elementIdx] + int(avi*self.ss.cfg.numVgprsPerDataPerVI)
          bpm = self.parentWriter.states.bpeCexternal * self.atomicW
          useBuffer = self.kernel["BufferStore"]
          if self.kernel["BufferStore"]: # yes, BufferStore here - use same addressing regs for this load
            addr0 = vgpr(addrDVgpr)
            addr1 = sgpr("SrdD", 4)
          else:
            addr0 = vgpr(addrDVgpr, 2)
            addr1 = ""
          # Calculate vgpr Index for 32-bit/64-bit instruction
          # DGEMM use SRCS[2] register
          vgprIdx = bpm // 4
          module.add(self.parentWriter.chooseGlobalRead(useBuffer, bpm, dataV + vgprIdx, \
                    addr0, addr1, soffset=0, offset=addrCalc.globalOffset,
                    comment="load D (atomic) bpm=%u vaw=%u"%(bpm,self.atomicW)))

      if self.kernel["InterleaveAlpha"] == 1 and self.applyAlpha:
        module.add(self._applyAlpha(self.kernel, self.gwvw, self.ss.elementSumIdx, elementIdx, self.tmpS01))

      if not self.kernel["BufferStore"]:
        # emitLdChange for 'D' (above) already computed addrDVgpr = addrD + offset
        # Only need to build the address here if emitLdChange for 'D' was NOT called
        if not (self.kernel["GlobalSplitU"] == 1 or (self.kernel["GlobalSplitUAlgorithm"] != "MultipleBufferSingleKernel")):
          offsetSrc = (self.tmpVgpr + 2) if self.beta else addrDVgpr

          module.add(VAddCOU32(vgpr(addrDVgpr+0), VCC(), vgpr(self.addrD+0), \
              vgpr(offsetSrc+0), "addrDVgpr = D + index*bytes (lo)"))
          module.add(VAddCCOU32(vgpr(addrDVgpr+1), VCC(), vgpr(self.addrD+1), \
              vgpr(offsetSrc+1), VCC(), "addrDVgpr = D + index*bytes (hi)"))

        # restore full exec mask for calculating addr of next element
        if self.edge and (self.beta or self.loadE or self.atomic):
          module.add(self.getEdgeMovInstType()(EXEC(), -1, "full mask -1 -> exec"))

      if self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":
        if self.ss.optSrdIncForRow and (addrCalc.rowInc or (self.kernel["CompactLoopStore"] and elementIdx == 0 and self.batchIdx == 0)) and self.storeRemap > 0:
          module.addComment1("StoreRemap: shift coord1 address MultipleBufferSingleKernel")
          if self.kernel["ProblemType"]["UseE"] and (self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1):
            # TODO Check if works with StreamK
            printExit("Use E does not support StoreRemapVectorWidth if GSU == 1.")
            # module.add(addrCalc.incrementToNextRow(self.kernel, "E", self.ss, self.tmpS01, isCompute=True))
          module.add(addrCalc.incrementToNextRow(self.kernel, "D", self.ss, self.tmpS01, forceinitrow0=1, overrideAfterPrimerRows=_emitOverrideRows))
          module.add(VMovB32(vgpr(self.tmpVgpr), addrCalc.rowInc, comment="set shift rows"))
          module.add(VAddU32(vgpr(self.parentWriter.vgprs.storeRemapCoord1), vgpr(self.parentWriter.vgprs.storeRemapCoord1), vgpr(self.tmpVgpr), "shift storeRemap coord1"))

    module.add(loadInputCode)

    # Opt Gate path: hoist Gate loads out of the per-element prolog loop.
    # Multi-dtype Gate uses one GateType dispatch for all loads.
    self._emitHoistedGateLoadPhase(module, bufferOOB)

    # Restore SrdC+2 = BufferOOB after subtile NonEdge C-load OOB gating (which may have set it to 0).
    if self.beta and not self.edge:
      mGuardSgpr = self.parentWriter.states.subtileM32ValidBlocksSgpr
      nGuardSgpr = self.parentWriter.states.subtileN16ValidBlocksSgpr
      if mGuardSgpr is not None or nGuardSgpr is not None:
        module.add(SMovB32(dst=sgpr("SrdC+2"), src="BufferOOB",
                           comment="restore SrdC+2 after subtile NonEdge C-load OOB gating"))

    if self.beta and self.kernel["StoreSyncOpt"]:
      self._storeSyncOpt(module)

    ########################################
    # AccVgpr read
    # Fused NLL weave (PostLoopStoreInNll 4d-3b): the up-front per-batch accvgpr_read
    # block would force ALL terminal MFMAs to retire before any store work, leaving no
    # MFMAs to hide the ds_bpermute latency. In weave mode the reads are popped PER PAIR
    # (into each pair's Phase1) at the paired-store site instead, in the same element
    # order so the AGPR->ValuC routing is byte-identical.
    # The subtile LocalSplitU epilogue sums the groups back into the
    # accumulators before the store (Subtile/SubtileLsu.emitLsuTileReduction)
    # unless it publishes to VGPRs, in which case it leaves its result in
    # ValuC exactly as the classic epilogue does -- which is what every
    # "LocalSplitU == 1" below is really asking about.
    _accHoldsResult = (self.kernel["LocalSplitU"] == 1
                       or (self.kernel["UseSubtileImpl"]
                           and not lsuPublishedVgprs(self.parentWriter)))
    _weaveMode = (self.parentWriter.states.subtileFusedWeave
                  and self.codeAccVgprRead is not None
                  and _accHoldsResult)
    # Store-site dispatch runs in _emitNonatomicAdd (separate method); expose the
    # decision there so per-pair accvgpr pops match the skipped up-front block.
    self._weaveMode = _weaveMode
    # When the store epilogue rewrites ValuC (bias / scaleAlphaVec / scaleAB-vector
    # / scaleCD / activation / alpha), the per-pair accvgpr_read that weave mode
    # normally sinks into Phase1 must instead be popped BEFORE the epilogue for
    # that element -- otherwise the epilogue operates on a ValuC that the read has
    # not yet populated (and then the read overwrites the epilogue's result). In
    # that case _emitNonatomicAdd pops each element's read (with pair readiness) at
    # the top of the element loop and the store site skips its own pop/readiness.
    # The no-epilogue weave path (validated / out_weave4) is unchanged.
    self._weaveReadBeforeEpilogue = _weaveMode and (
      self.parentWriter.states.useBias == DataDirection.READ or
      self.kernel.get("ActivationFuncCall", False) or
      self.applyAlpha or
      self.kernel["ProblemType"].get("UseScaleAlphaVec", 0) or
      self.kernel["ProblemType"].get("UseScaleAB", "") == "Vector" or
      self.kernel["ProblemType"].get("UseScaleCD", False)
    )
    # Weave mode emits the accvgpr reads per-pair in the _emit16bitSubtilePairedStore
    # path below, so it must not pop them here. It implies LocalSplitU == 1, which
    # already excludes the LocalSplitU > 1 arm.
    if not _weaveMode and self.codeAccVgprRead is not None and (_accHoldsResult or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel"):
      regsPerScalar = self.parentWriter.states.bpeCinternal // self.parentWriter.states.bpr # register per scalar
      if self.kernel["MIArchVgpr"] and self.kernel["LocalSplitU"] > 1 and not self.kernel["UseSubtileImpl"]:
        tmpStartVgprValuC = self.parentWriter.states.c.startVgprValu
        self.parentWriter.states.c.startVgprValu = 0
        module.add(RegSet("v", "vgprValuC", 0))
      # loop over store instructions within one batch
      for elementIdx in range(len(self.batchElements)):
        # loop over scalars within one store instruction
        for vi in range(self.gwvw):
          # loop over registers within one scalar
          for rIdx in range(0, regsPerScalar):
            # upstream refactored the staging-reg index into _epilogueStagingReg;
            # keep the epilogue [G] acc->arch resolve-then-flip (LB-1) on top of it.
            rh = replaceHolder(self.codeAccVgprRead.popFirstItem(), self._epilogueStagingReg(elementIdx, vi, rIdx))
            # see codeMulAlpha above.
            if not self.kernel["UseSubtileImpl"]:
              with logical_region("epilogueAccVgprRead"):
                rh = maybe_logical_leaf(rh)
            module.add(rh)

      if self.kernel["MIArchVgpr"] and self.kernel["LocalSplitU"] > 1:
        self.parentWriter.states.c.startVgprValu = tmpStartVgprValuC
        module.add(RegSet("v", "vgprValuC", tmpStartVgprValuC))

    elif self.kernel["LocalSplitU"] > 1:
      # read from LSU VGPRs
      regsPerScalar = self.parentWriter.states.bpeCinternal // self.parentWriter.states.bpr # register per scalar
      if self.ss.lsuStartVgprOffset > 0:
        for elementIdx in range(len(self.batchElements)):
          for vi in range(self.gwvw):
            for rIdx in range(0, regsPerScalar):
              idx = self.ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi + rIdx - self.parentWriter.states.c.startVgprValu
              module.add(VMovB32(vgpr("ValuC+%u"%(idx)), vgpr("ValuC+%u"%(idx + self.ss.lsuStartVgprOffset)), comment="load from "+str(idx + self.ss.lsuStartVgprOffset)+" to "+str(idx) ))
      self.ss.lsuStartVgprOffset += len(self.batchElements) * self.gwvw * regsPerScalar

      if not self.kernel["MIArchVgpr"]:
        module.add(SNop(1, "2 wait states required before reading vgpr"))

    if self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":
      module.addComment1("store after Acc, "+"GSU: "+str(self.kernel["GlobalSplitU"]))

    storeCodeGSUSK = Module("GroupLoadStore")
    if self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":#GSUGSU
      storeWidth = self.kernel["StoreVectorWidth"]
      for elementIdx in range(0, len(self.batchElements)):
        addrCalc: AddrCalculation = self.ss.elementAddr[elementIdx]
        if self.batchIdx == 0 and elementIdx == 0:
          addrDVgpr = addrCalc.addrDVgpr
          storeCodeGSUSK.add(vectorStaticMultiply(vgpr(addrDVgpr), vgpr("Serial"), storeWidth * self.parentWriter.states.bpeCinternal, ContinuousRegister(self.tmpS01, 1)))
          storeCodeGSUSK.add(SMovB32(dst=sgpr(self.tmpS01), src=0, comment="Init sgpr offset"))
          storeCodeGSUSK.addSpaceLine()
        if (self.kernel["ProblemType"]["UseE"] and not self.kernel["ProblemType"]["Gradient"]) and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
          vgprIdx = self.ss.elementSumIdx[elementIdx] - self.parentWriter.states.c.startVgprValu
          vgprDst = self.activationSetPCStruct.vgprActCopy if mergeActFuncCall else "ValuC+%d"%vgprIdx
          module.add(self.parentWriter.addStore(self.kernel, self.ss, 'E', addrCalc, vgprDst, self.tmpS01, self.edge,
                                                elementIdx=elementIdx, batchIdx=self.batchIdx,
                                                overrideAfterPrimerRows=self._lookaheadRowInc(elementIdx), comment="store E"))

        sumIdx = self.ss.elementSumIdx[elementIdx]
        if self.storeRemap:
          rpe = self.parentWriter.states.bpeCinternal // self.parentWriter.states.bpr
          module.add(self.parentWriter.storeRemapAddLocalWrite(self.kernel, self.ss, addrCalc, sumIdx*rpe))
          # Column Block Shape has been written to LDS
          # Now read back and write out to global memory
      # module.add(storeCodeGSUSK)

    if self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel" and self.storeRemap:
      if self.parentWriter.StoreRemapLastBatch == 1:
        module.addComment1("Handle local read and global write")
        tmpInrSgpr = self._epilogScratchSgpr(2)
        storeModule, numNewStores = self.parentWriter.storeRemapAddStore(self.kernel, self.tmpVgpr, tmpInrSgpr, self.edge, self.parentWriter.StoreRemapLastBatch)
        self._epilogScratchFree(tmpInrSgpr)
        module.add(storeModule)
        self.storesIssued += numNewStores

    gsuComponent = Component.GSU.find(self.parentWriter)
    module.add(gsuComponent.globalWriteBatchProlog(self.parentWriter, self.kernel, self.tmpVgpr, self.tmpVgprSize, self.tmpVgprDynamic, \
                                                   self.batchIdx, self.ss, self.gwvw, self.batchElements, \
                                                   self.beta, self.edge, sumIdxGSUSYNC, addrCalc))

    # rC *= alpha
    if self.kernel["InterleaveAlpha"] != 1 and self.applyAlpha and not self.parentWriter.alphaBeforeLoadC:
      module.addComment1("rC *= alpha batchElements=%s"%self.batchElements)
      if self.codeMulAlpha is None:
        elementIdx = 0
        while elementIdx < len(self.batchElements):
          isEnd = (elementIdx == len(self.batchElements) - 1)
          if not isEnd and (self.ss.elementSumIdx[elementIdx] + 1 == self.ss.elementSumIdx[elementIdx + 1]) and (self.ss.elementSumIdx[elementIdx] % 2 == 0):
            module.add(self._applyAlpha(self.kernel, self.gwvw, self.ss.elementSumIdx, elementIdx, self.tmpS01, usePK=True))
            elementIdx += 2
          else:
            module.add(self._applyAlpha(self.kernel, self.gwvw, self.ss.elementSumIdx, elementIdx, self.tmpS01))
            elementIdx += 1
      else:
          regsPerScalar = self.parentWriter.states.bpeCinternal // self.parentWriter.states.bpr # register per scalar
          interleaveAlpha = self._interleaveAlphaWithPack()
          for elementIdx in range(len(self.batchElements)):
            elementAlpha = Module("alphaElement")
            for vi in range(self.gwvw):
              rh = replaceHolder(self.codeMulAlpha.popFirstItem(), self.ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi - self.parentWriter.states.c.startVgprValu)
              if (self.kernel["GlobalSplitU"] == 1) and (self.kernel["ProblemType"]["ComputeDataType"].isSingle() and self.kernel["ProblemType"]["DataType"].isInt8()):
                srcRegName = rh.getParams()[2].getCompleteRegName()
                elementAlpha.add(VCvtI32toF32(dst=vgpr(srcRegName), src=vgpr(srcRegName), comment="Convert MI out reg to fp32"))
              # epilogue [G] acc->arch resolve-then-flip (LB-1): see codeMulAlpha above.
              if not self.kernel["UseSubtileImpl"]:
                with logical_region("epilogueMulAlpha"):
                  rh = maybe_logical_leaf(rh)
              elementAlpha.add(rh)
            if interleaveAlpha:
              self._alphaPerElement[elementIdx] = elementAlpha
            else:
              module.add(elementAlpha)

  def _epilog(self, module: Module):
    # return registers to pool:
    lastDataD       = -1
    lastDataE       = -1
    checkedDataBias = {}
    checkedDataGate = {}
    checkedDataScaleAVec = {}
    checkedDataScaleBVec = {}
    checkedDataScaleAlphaVec = {}
    for elementIdx in range(len(self.batchElements)):
      sumIdxGSUSYNC = self.ss.elementSumIdx[elementIdx]
      if not self.ss.sharedColDVgprs:
        addrCalc: AddrCalculation = self.ss.elementAddr[elementIdx]
        addrEVgpr    = addrCalc.addrEVgpr
        addrDVgpr    = addrCalc.addrDVgpr
        addrGSUSyncVgprs    = addrCalc.addrGSUSyncVgprs
        addrCVgpr    = addrCalc.addrCVgpr
        addrBiasVgpr = addrCalc.addrBiasVgpr
        addrGateVgpr = addrCalc.addrGateVgpr
        addrScaleAVecVgpr = addrCalc.addrScaleAVecVgpr
        addrScaleBVecVgpr = addrCalc.addrScaleBVecVgpr
        addrScaleAlphaVecVgpr = addrCalc.addrScaleAlphaVecVgpr
        if addrEVgpr != None:
          self.parentWriter.vgprPool.checkIn(addrEVgpr)
        self.parentWriter.vgprPool.checkIn(addrDVgpr)
        if addrCVgpr != addrDVgpr:
          self.parentWriter.vgprPool.checkIn(addrCVgpr)
        if addrGSUSyncVgprs != None:
          self.parentWriter.vgprPool.checkIn(addrGSUSyncVgprs)
        if addrBiasVgpr != None:
          self.parentWriter.vgprPool.checkIn(addrBiasVgpr)
        # No-opt path: addrGateVgpr aliases addrDVgpr
        if addrGateVgpr != None and addrGateVgpr != addrDVgpr:
          self.parentWriter.vgprPool.checkIn(addrGateVgpr)
        if addrScaleAVecVgpr != None:
          self.parentWriter.vgprPool.checkIn(addrScaleAVecVgpr)
        if addrScaleBVecVgpr != None:
          self.parentWriter.vgprPool.checkIn(addrScaleBVecVgpr)
        if addrScaleAlphaVecVgpr != None:
          self.parentWriter.vgprPool.checkIn(addrScaleAlphaVecVgpr)

      data = self.ss.elementData[elementIdx]
      if data != 0:
        if data != lastDataD:
          self.parentWriter.vgprPool.checkIn(data)
        lastDataD = data

      dataBias = self.ss.elementDataBias[elementIdx]
      if dataBias != 0:
        if dataBias not in checkedDataBias:
          self.parentWriter.vgprPool.checkIn(dataBias)
        checkedDataBias[dataBias] = 1

      dataE = self.ss.elementDataE[elementIdx]
      if dataE != 0:
        if dataE != lastDataE:
          self.parentWriter.vgprPool.checkIn(dataE)
        lastDataE = dataE

      if self.ss.emitGateResidual:
        dataGate = self.ss.elementDataGate[elementIdx]
        if dataGate != 0:
          if dataGate not in checkedDataGate:
            self.parentWriter.vgprPool.checkIn(dataGate)
          checkedDataGate[dataGate] = 1

      if self.ss.fusedRSRecv:
        self.parentWriter.vgprPool.checkIn(self.ss.elementDataRecv[elementIdx])

      def checkScaleVec(dataScaleVec, checkedDataScaleVec):
        if dataScaleVec != 0:
          if dataScaleVec not in checkedDataScaleVec:
            self.parentWriter.vgprPool.checkIn(dataScaleVec)
          checkedDataScaleVec[dataScaleVec] = 1

      checkScaleVec(self.ss.elementDataScaleAVec[elementIdx], checkedDataScaleAVec)
      checkScaleVec(self.ss.elementDataScaleBVec[elementIdx], checkedDataScaleBVec)
      checkScaleVec(self.ss.elementDataScaleAlphaVec[elementIdx], checkedDataScaleAlphaVec)

    self.ss.firstBatch = False
    self.ss.checkInTempVgprC()
    if self.kernel["_GlobalAccumulation"] != "MultipleBufferSingleKernel" and self.storeRemap:
      if self.parentWriter.StoreRemapLastBatch == 1:
        module.addComment1("Handle local read and global write")
        # this seems buggy? it's possible to issue more than one stores for SR
        # module.add(self.storeRemapAddStore(kernel, tmpVgpr, tmpS01, edge))
        # storesIssued += 1
        tmpInrSgpr = self._epilogScratchSgpr(2)
        storeModule, numNewStores = self.parentWriter.storeRemapAddStore(self.kernel, self.tmpVgpr, tmpInrSgpr, self.edge, self.parentWriter.StoreRemapLastBatch)
        self._epilogScratchFree(tmpInrSgpr)
        module.add(storeModule)
        self.storesIssued += numNewStores

    if self.parentWriter.states.serializedStore:
      module.add(SNop(0, "1 wait state required when next inst writes vgprs held by previous dwordx4 store inst"))

    if self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":
      module.addCommentAlign("GW end") #GSUSYNC

  def _emitAdd(self, module: Module):
    if self.atomic:
      del self.tmpVgpr # catch bugs
      if self.parentWriter.states.useAtomicPkAddBF16:
        self._emitAtomicPkAddBF16(module)
      elif self.parentWriter.states.useAtomicAdd:
        self._emitAtomicAdd(module)
      else:
        self._emitCasAdd(module)
    else:
      self._emitNonatomicAdd(module)

  def _emitGateCvt(self, dataGate, gateDtype):
    cvtMod = Module("GateCvt_%s" % gateDtype.toNameAbbrev())
    if gateDtype.isSingle():
      pass
    elif gateDtype.isHalf():
      for vi in range(self.gwvw - 1, -1, -1):
        sel = HighBitSel.LOW if (vi % 2) == 0 else HighBitSel.HIGH
        cvtMod.add(ECvtF16toF32(dst=vgpr(dataGate + vi), src=vgpr(dataGate + vi // 2), sel=sel,
          comment="GateCvt[h]: f16 -> f32 (vi=%d)"%vi))
    elif gateDtype.isBFloat16():
      # bf16 = top 16 bits of an f32; lo half shifts up, hi half masks.
      for vi in range(self.gwvw - 1, -1, -1):
        if (vi % 2) == 0:
          cvtMod.add(VLShiftLeftB32(dst=vgpr(dataGate + vi), shiftHex=16, src=vgpr(dataGate + vi // 2),
            comment="GateCvt[bf16]: lo bf16 -> f32 (vi=%d)"%vi))
        else:
          cvtMod.add(VAndB32(dst=vgpr(dataGate + vi), src0=hex(0xffff0000), src1=vgpr(dataGate + vi // 2),
            comment="GateCvt[bf16]: hi bf16 -> f32 (vi=%d)"%vi))
    elif gateDtype.isAnyFloat8() or gateDtype.isAnyBFloat8():
      # PK-cvt 2 elements per instruction into a tmp, then move to dataGate.
      isFP8 = gateDtype.isAnyFloat8()
      CvtPk = ECvtPkFP8toF32 if isFP8 else ECvtPkBF8toF32
      cvtTmp = self.tmpVgpr
      for vi in range(((self.gwvw - 1) // 2) * 2, -1, -2):
        sel = HighBitSel.LOW if (vi % 4) == 0 else HighBitSel.HIGH
        cvtMod.add(CvtPk(dst=vgpr(cvtTmp, 2), src=vgpr(dataGate + vi // 4), sel=sel,
          comment="GateCvt[%s]: 2x8bit -> 2xf32 (vi=%d)"%(gateDtype.toNameAbbrev(), vi)))
        for j in range(2):
          if (vi + j) < self.gwvw:
            cvtMod.add(VMovB32(dst=vgpr(dataGate + vi + j), src=vgpr(cvtTmp + j),
              comment="GateCvt[%s]: store f32 (vi=%d)"%(gateDtype.toNameAbbrev(), vi + j)))
    elif gateDtype.isInt8():
      # int8 = 4 signed bytes/dword; extract+sign-extend byte (vi%4) to i32, then -> f32.
      for vi in range(self.gwvw - 1, -1, -1):
        dst = dataGate + vi
        if (vi % 4) != 3:
          cvtMod.add(VMovB32(dst=vgpr(self.tmpVgpr), src=hex((vi % 4) * 8), comment="byte offset"))
          cvtMod.add(VBfeI32(dst=vgpr(dst), src0=vgpr(dataGate + vi // 4), src1=vgpr(self.tmpVgpr), src2=8,
            comment="GateCvt[i8]: int8 -> int32 (vi=%d)"%vi))
        else:
          cvtMod.add(VAShiftRightI32(dst=vgpr(dst), shiftHex=24, src=vgpr(dataGate + vi // 4),
            comment="GateCvt[i8]: int8(byte3) -> int32 (vi=%d)"%vi))
        cvtMod.add(VCvtI32toF32(dst=vgpr(dst), src=vgpr(dst), comment="GateCvt[i8]: int32 -> f32 (vi=%d)"%vi))
    elif gateDtype.isInt32():
      # int32 = 1 value/dword; cvt in place to f32.
      for vi in range(self.gwvw - 1, -1, -1):
        cvtMod.add(VCvtI32toF32(dst=vgpr(dataGate + vi), src=vgpr(dataGate + vi),
          comment="GateCvt[i32]: int32 -> f32 (vi=%d)"%vi))
    else:
      raise RuntimeError(
          "GateResidual: unsupported gate dtype %s" % str(gateDtype))
    return cvtMod

  def _emitHoistedGateLoadPhase(self, module: Module, bufferOOB):
    """Concrete G1 opt path: emit the hoisted Gate prolog loads."""
    if not (self.ss.emitGateResidual and
            (self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1 or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel")):
      return
    if not self.ss.optSingleColVgpr:
      return  # no-opt path keeps the per-element load in the prolog loop
    gateList = list(self.kernel["ProblemType"].get("GateResidualDataTypeList", []))
    if not gateList:
      return
    multi = len(gateList) > 1

    labels = self.parentWriter.labels
    endLabel = Label(labels.getNameInc("GateLoadAll_End"), "")
    savedBpe = self.parentWriter.states.bpeGate

    def _emitLoadsFor(gDtype):
      bpe = max(1, int(self.parentWriter.states.bpr * gDtype.numRegisters()))
      self.parentWriter.states.bpeGate = bpe
      self.ss.singleColGateAddrUpdated = False
      seen = set()
      for ei, element in enumerate(self.batchElements):
        addrCalc = self.ss.elementAddr[ei]
        dataGate = self.ss.elementDataGate[ei]
        if dataGate == 0 or dataGate in seen:
          continue
        seen.add(dataGate)
        addrGateVgpr = addrCalc.addrGateVgpr  # opt: gate's own sharedColGateVgprs
        addrCalc.globalOffsetGate = addrCalc.coordOffset0 * bpe
        module.add(addrCalc.emitLdChange(
            self.kernel, self.ss, 'Gate', self.edge, self.beta, self.ss.elementMask[ei],
            bufferOOB, (ei == 0), self.tmpVgpr, self.tmpSgpr, addrGateVgpr, self.addrD, 0))
        module.add(self.parentWriter.readInput(
            self.kernel, self.ss, 'Gate', gDtype, addrCalc, element[3], dataGate,
            self.gwvw, addrGateVgpr, self.tmpS01, ei, self.batchIdx,
            overrideAfterPrimerRows=self._lookaheadRowInc(ei)))

    if not multi:
      # single-dtype: no GateType dispatch needed, just the loads.
      _emitLoadsFor(gateList[0])
    else:
      typeLabels = [Label(labels.getNameInc("GateLoadAll_%s"%g.toNameAbbrev()), "") for g in gateList]
      typeLabels.append(endLabel)
      for i, nextLabel in enumerate(typeLabels[1:]):
        gDtype = gateList[i]
        module.add(typeLabels[i])
        module.add(self.parentWriter.getSCMPKInstruction(
            "LGU32", "GateType", gDtype.value, comment="GateType != %u"%gDtype.value))
        module.add(SCBranchSCC1(nextLabel.getLabelName(), "Branch if true (try next gate dtype)"))
        _emitLoadsFor(gDtype)
        module.add(SBranch(labelName=endLabel.getLabelName(), comment="Branch to GateLoadAll end"))
    module.add(endLabel)
    self.parentWriter.states.bpeGate = savedBpe

  def _emitGateCvtAllPhase(self, module: Module, interleaveStoreVmcnt: bool):
    """Wait for hoisted single-dtype Gate loads, or convert all multi-dtype
    Gate values under one GateType dispatch."""
    if not (self.ss.emitGateResidual and
            (self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1 or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel")):
      return
    gateList = list(self.kernel["ProblemType"].get("GateResidualDataTypeList", []))
    if len(gateList) <= 1:
      # Hoisted Gate loads are issued after all C/E loads, but globalStoreWait
      # counts them as interleaved per element. When Gate is the only global
      # load in the batch the two orders match, so the per-element wait is exact.
      gateOnlyLoads = interleaveStoreVmcnt and not self.beta and not self.loadE
      if self.ss.optSingleColVgpr and not gateOnlyLoads:
        module.add(SWaitCnt(vlcnt=0, comment="GateResidual: wait for hoisted single-dtype gate loads"))
      return

    labels = self.parentWriter.labels
    cvtEndLabel = Label(labels.getNameInc("GateCvtAll_End"), "")
    cvtTypeLabels = [Label(labels.getNameInc("GateCvtAll_%s"%g.toNameAbbrev()), "") for g in gateList]
    cvtTypeLabels.append(cvtEndLabel)

    # Wait once for all Gate loads before the branch-once conversion.
    module.add(SWaitCnt(vlcnt=0, comment="GateResidual: wait for prolog gate loads (branch-once cvt)"))
    for i, nextLabel in enumerate(cvtTypeLabels[1:]):
      gDtype = gateList[i]
      module.add(cvtTypeLabels[i])
      module.add(self.parentWriter.getSCMPKInstruction(
          "LGU32", "GateType", gDtype.value, comment="GateType != %u"%gDtype.value))
      module.add(SCBranchSCC1(nextLabel.getLabelName(), "Branch if true (try next gate dtype)"))
      seen = set()
      for ei in range(len(self.batchElements)):
        dg = self.ss.elementDataGate[ei]
        if dg != 0 and dg not in seen:
          seen.add(dg)
          module.add(self._emitGateCvt(dg, gDtype))
      module.add(SBranch(labelName=cvtEndLabel.getLabelName(), comment="Branch to GateCvtAll end"))
    module.add(cvtEndLabel)

  def _emitNonatomicAdd(self, module: Module):
    ########################################
    # Not Atomic
    ########################################
    # edge has v_cndmask so loads or stores may not issue, hard to track vmcnt:
    interleaveStoreVmcnt = self.parentWriter.states.interleaveStoreVmcnt and not self.edge

    for elementIdx in range(len(self.batchElements)):
      for vi in range(self.gwvw):
        sumIdxV = self.ss.elementSumIdx[elementIdx] + vi
        newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
        # covers sgemm, gemm_ex(HHS/HSS/BBS/BSS (HPA=T)), int8 (int8x4?)
        if self.kernel["ProblemType"]["ComputeDataType"].isInt32() or \
            self.kernel["ProblemType"]["ComputeDataType"].isSingle(): # covers sgemm/gemm_ex(HHS/HSS/BBS/BSS)
            if self.debugConfig["ForceExpectedValue"]:
              module.add(VMovB32(vgpr("ValuC+%u"%newSumIdxV), self.debugConfig["ValueCExpectedValue"], "force expected value" ))
            if self.parentWriter.db["ForceVSerial"]:
              module.add(VMovB32(vgpr("ValuC+%u"%newSumIdxV), vgpr("Serial"), "force expected value to serial" ))
            if self.parentWriter.db["CheckValueC"]:
              module.add(SMovB32(sgpr(self.tmpS01), self.debugConfig["ValueCExpectedValue"], "Move expected value"))
              module.add(self.parentWriter.getCmpAssert(self.parentWriter.asmAssert.eq, vgpr("ValuC+%u"%newSumIdxV), sgpr(self.tmpS01)))

    ########################################
    # wait for batched load
    # Here we wait all
    if not interleaveStoreVmcnt:
      waitcntInst = self.globalStoreWait(0, [], 0, 0, False)
      if waitcntInst:
        module.add(waitcntInst)

    if self.kernel["ProblemType"]["StochasticRounding"]:
      if self.parentWriter.states.asmCaps["v_prng_b32"]:
        vgprRND = self.parentWriter.vgprPool.checkOut(1, tag="_emitNonatomicAdd_vgprRND")
      else:
        # legacy PRNG approach needs extra 2 VGPRs
        # Ref.: Module("StochasticRoundingCvt")
        vgprRND = self.parentWriter.vgprPool.checkOut(3, tag="_emitNonatomicAdd_vgprRND2")

    # Multi-dtype Gate: branch-once cvt of all loaded gate values to f32.
    self._emitGateCvtAllPhase(module, interleaveStoreVmcnt)

    module.addComment1("apply mask, calc new C and issue writes")
    # module.add(self.getBomb()) # can see store addresses just before the store inst

    activationCDataType = self.kernel["ProblemType"]["ActivationComputeDataType"]

    if self.kernel["_GlobalAccumulation"] != 'MultipleBuffer':
      if self.kernel["ProblemType"]["DestDataType"].isBFloat16() and self.kernel["ProblemType"]["HighPrecisionAccumulate"] \
          and not self._pairedStoreClobbersBf16Consts():
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprBf16Mask), "0xffff0000", comment="mask for pack two bfloat16 element to 32bit" ))
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprFp32Nan), "0x7fff0000", comment="fp32 Nan" ))
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprBf16Inc), "0x7fff", comment="rounding bias for bfloat16" ))
    # is16bitSubtile: controls partner-lane address setup for dwordx4 paired-subtile stores.
    # Must match is16bitSubtilePaired (per-element store dispatch) exactly.
    # Excluded for "MultipleBufferSingleKernel" and "MultipleBuffer" (StreamK partial-tile
    # workspace path) — both write float32 to workspace, not 16bit to D output.
    isSubtileNonEdge = (
      self.kernel.get("UseSubtileImpl") and not self.edge
      and self.kernel["_GlobalAccumulation"] not in ("MultipleBufferSingleKernel", "MultipleBuffer")
    )
    is16bitSubtile = (
      isSubtileNonEdge
      and (self.kernel["ProblemType"]["DestDataType"].isBFloat16() or
           self.kernel["ProblemType"]["DestDataType"].isHalf())
      and self.kernel["ProblemType"]["HighPrecisionAccumulate"]
      and self.kernel["WavefrontSize"] != 32  # wave32: skip permute-based packed store (uses wave64-only ops)
    )
    # Deferring the stores into storeCode hoists the bias/scaleAlphaVec epilogue
    # ahead of them, which only pays off for the MXF4 coalesced store. Other
    # is16bitSubtile uses (partner-lane address setup, store dispatch) are shared
    # and stay unscoped.
    is16bitSubtileMxf4 = is16bitSubtile and isMxf4SubtilePath(self.kernel)
    # MX-fp8 takes the MXF4 grouped layout: the OOB guards and D stores go after
    # all of the beta math, so no store-skip branch is taken with C loads in flight.
    _pt = self.kernel["ProblemType"]
    is16bitSubtileMxf8 = is16bitSubtile \
        and _pt["DataTypeA"].is8bitFloat() and _pt["DataTypeB"].is8bitFloat() \
        and bool(_pt["MXBlockA"] or _pt["MXBlockB"])
    groupSubtileStores = is16bitSubtileMxf4 or is16bitSubtileMxf8
    # fused-A2A PUSH pass: the A2A tiles go to the LOCAL D output and the cross-card
    # move is an SDMA copy issued afterwards, not a CU store.  Those stores must bypass
    # L2 (sc1) because gfx950's L2 is coherent only within one XCD while the SDMA engine
    # reads from HBM -- an L2-resident tile would be copied stale.
    fusedA2APushPass = self.kernel["ProblemType"]["FusedA2A"] in ("GemmA2A", "GemmRS") and \
                       self.parentWriter.states.fusedA2ADispatchMode == "PUSH"

    if is16bitSubtile:
      assert self.kernel["BufferStore"], \
        "UseSubtileImpl 16bit optimized store requires BufferStore=1"
      # The permlane16 mapping is specific to the gfx950 wave64 MI16 paired-store
      # geometry.  Keep the established ds_bpermute implementation everywhere
      # else; those kernels may not have v_permlane16_swap or the same lane layout.
      # MT320x256 (MIWaveTile [10,8]): the serial store (plain NLL / post-loop /
      # Lend fused) still uses ds_bpermute as the vPack WAR fence. Fused PLSIN
      # Weave places last-K MFMAs between pairs, so that arm is eligible for
      # v_permlane16_swap. See plsinStorePermlane16Active.
      self._permlane16Active = plsinStorePermlane16Active(
        self.kernel, self._weaveMfmaGroups())
      # Merging holds one pair's payload while the next is packed, so nothing may
      # separate the two stores: a branch or an exec mask between them would leave
      # the merge half-issued with no way to recover the held payload. The
      # full-tile fused arm gives that -- it elides both the M guard and the
      # align8 mask, since every block is full there (see useAlign8 below).
      # Elsewhere the align8 mask is per (blockIdxM, blockIdxN), and a merged
      # store draws its lanes from two different M blocks, so it cannot be
      # expressed as one mask without re-deriving it in merged-lane coordinates.
      vPermAddr = self.cvtVgprStruct.vgprPermAddr
      vTmp = self.cvtVgprStruct.vgprBf16Temp  # reuse scratch temp before it's used for mask init
      if self._permlane16Active and self.parentWriter.states.subtileHoistedPermAddr:
        module.addComment1("permlane16 row-byte delta already hoisted out of the batch preamble")
      elif self._permlane16Active:
        # The two-`v_permlane16_swap` shuffle needs no ds_bpermute,
        # so the partner-lane address is dead.  Repurpose the vPermAddr slot to hold
        # the per-lane-group row-byte delta that compensates the permlane16 lane
        # reordering.  With permlane16 swap(0<->2),(1<->3), destination lane-group
        # lg holds:  lg0->sba0 rows0-7, lg1->sba1 rows0-7, lg2->sba0 rows8-15,
        # lg3->sba1 rows8-15 (sba0 at M-base+0..15, sba1 at M-base+16..31).  So the
        # dwordx4 must land at effective byte offsets [0,32,16,48] for lg=[0,1,2,3].
        # addrDVgpr already contributes lane_group*8 bytes, so the extra delta is
        # [0,24,0,24] = (lg&1)*24 bytes = (lg&1)*12 rows.  vLGDelta (lg*8) is left
        # untouched below so the scalar/orphan fallback keeps its own addressing.
        bpeDest = self.parentWriter.states.bpeCexternalGSU1
        module.addComment1("permlane16 dwordx4: per-lane-group row-byte delta = (lane_group&1)*12 rows")
        module.add(VAndB32(dst=vgpr(vPermAddr), src0=self.kernel["WavefrontSize"]-1, src1=vgpr("Serial"), comment="lane_id & (WS-1)"))
        module.add(VLShiftRightB32(dst=vgpr(vPermAddr), shiftHex=4, src=vgpr(vPermAddr), comment="lane_group = lane_id >> 4"))
        module.add(VAndB32(dst=vgpr(vPermAddr), src0=1, src1=vgpr(vPermAddr), comment="lane_group & 1"))
        module.add(VMulLOU32(dst=vgpr(vPermAddr), src0=vgpr(vPermAddr), src1=12*bpeDest, comment="(lane_group&1)*12 rows = permlane16 row-byte delta"))
      else:
        module.addComment1("16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address")
        module.add(VAndB32(dst=vgpr(vTmp),     src0=self.kernel["WavefrontSize"]-1, src1=vgpr("Serial"), comment="lane_id & (WS-1)"))
        module.add(VAndB32(dst=vgpr(vPermAddr), src0=self.kernel["WavefrontSize"]-1, src1=vgpr("Serial"), comment="copy of lane_id"))
        module.add(VPermlane32SwapB32(dst=vgpr(vTmp), src=vgpr(vTmp), comment="lane XOR 32 swap"))
        module.add(SNop(waitState=0, comment="delay after v_permlane32_swap"))
        module.add(VPermlane16SwapB32(dst=vgpr(vTmp), src=vgpr(vTmp), comment="lane XOR 16 swap"))
        # Exec mask: lanes where both XOR swaps changed the value (i.e., the 'first' half of each pair)
        # selects lanes 0-15 and 32-47 within the wave.
        #
        # Borrow the batch's own tmpS01 rather than checking out a fresh aligned
        # pair. PLSIN's fused store raises the whole-kernel SGPR high-water, and
        # the runtime-exclusive partial-fixup path shares its register file, so
        # on skewed tiles there is no free 2-aligned pair left and the checkout
        # hard-fails with no valid solution. tmpS01 is already a 2-aligned pair
        # on this wave64-only path and is dead here -- it is written per-element
        # later in the store loop -- so a one-shot mask costs nothing.
        #
        # The scope widened from fp4 to every kernel with a fused store, and the
        # argument carries over because none of it is about the operand type: the
        # pair is 2-aligned by the wave64 path, and what makes it dead is the
        # per-element write that follows in the store loop, which is the same
        # code for both types. Measured on an MXFP8 DepthU-128 MIWaveTile [8,4]
        # kernel, the SGPR high-water comes out lower with the fused store than
        # without it (next_free_sgpr 90 against 102), so the borrow does not
        # trade one shortage for another.
        _borrowTmpS01 = plsinStoreScope(self.kernel)
        stmp = self.tmpS01 if _borrowTmpS01 \
          else self.parentWriter.sgprPool.checkOutAligned(2, 2, tag="_emitNonatomicAdd_stmp")
        module.add(SMovB32(dst=sgpr(stmp), src="0x0000ffff", comment="select lanes 0-15, 32-47"))
        module.add(SMovB32(dst=sgpr(stmp+1), src="0xffff0000"))
        module.add(VCndMaskB32(dst=vgpr(vTmp), src0=vgpr(vTmp), src1=vgpr(vPermAddr), src2=sgpr(stmp,2), comment="restore original lane_id for selected lanes"))
        if not _borrowTmpS01:
          self.parentWriter.sgprPool.checkIn(stmp)
        module.add(VLShiftLeftB32(dst=vgpr(vPermAddr), shiftHex=2, src=vgpr(vTmp), comment="partner_lane * 4 = ds_permute byte addr"))
      # Pre-compute lane_group*8 once; reused as the row-byte address correction in every
      # paired dwordx4 store (addrDVgpr encodes lane_group*8 but we need lane_group*16).
      vLGDelta = self.cvtVgprStruct.vgprLaneGroupDelta
      if self.parentWriter.states.subtileHoistedLaneGroupDelta:
        module.addComment1("16bit dwordx4: lane_group*8 already hoisted out of the batch preamble")
      else:
        module.addComment1("16bit dwordx4: pre-compute lane_group*8 row-byte correction")
        module.add(VAndB32(dst=vgpr(vLGDelta), src0=self.kernel["WavefrontSize"]-1, src1=vgpr("Serial"),
                           comment="lane_id = Serial & (WS-1)"))
        module.add(VLShiftRightB32(dst=vgpr(vLGDelta), shiftHex=4, src=vgpr(vLGDelta),
                                   comment="lane_group = lane_id >> 4"))
        module.add(VLShiftLeftB32(dst=vgpr(vLGDelta), shiftHex=3, src=vgpr(vLGDelta),
                                  comment="vgprLaneGroupDelta = lane_group * 8"))
      # Compute bpe scale shift once (compile-time constant); used inside
      # _emit16bitSubtilePairedStore to adjust addrDVgpr inline without
      # modifying it in place, so no restore loop is needed after the stores.
    elif self.kernel["_GlobalAccumulation"] != 'MultipleBuffer':
      if self.kernel["ProblemType"]["DestDataType"].isFloat8_fnuz() and self.kernel["ProblemType"]["HighPrecisionAccumulate"]:
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprFp8NanInf), "0x207", comment="Nan and +/- inf" ))
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprFp8Max), "0x43700000", comment="Fp8 Max value 240 as float32" ))
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprFp8Min), "0xc3700000", comment="Fp8 Min value -240 as float32" ))
      elif self.kernel["ProblemType"]["DestDataType"].isFloat8() and self.kernel["ProblemType"]["HighPrecisionAccumulate"]:
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprFp8NanInf), "0x207", comment="Nan and +/- inf" ))
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprFp8Max), "0x43E00000", comment="Fp8 Max value 448 as float32" ))
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprFp8Min), "0xc3E00000", comment="Fp8 Min value -448 as float32" ))
      elif self.kernel["ProblemType"]["DestDataType"].isAnyBFloat8() and self.kernel["ProblemType"]["HighPrecisionAccumulate"]:
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprBF8NanInf), "0x207", comment="Nan and +/- inf" ))
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprBF8Max), "0x47600000", comment="BF8 Max value 57344 as float32" ))
        module.add(VMovB32(vgpr(self.cvtVgprStruct.vgprBF8Min), "0xc7600000", comment="BF8 Min value -57344 as float32" ))

    storeCode = Module("GroupLoadStore")
    needStoreWaitAlu = False
    vlcntTotalIssued = self.loadsBetaIssued + self.loadsEIssued + self.loadsGateIssued
    dscntTotalIssued = self.localLoadsBiasIssued + self.loadsScaleAVecIssued + self.loadsScaleBVecIssued + self.loadsScaleAlphaVecIssued
    if self.tdmStoreLoadC:
      vlcntTotalIssued -= self.loadsBetaIssued
      dscntTotalIssued += self.loadsBetaIssued
    waitCnter = [vlcntTotalIssued, dscntTotalIssued]
    tdmStore = self.tdmStoreLdsBase is not None
    tdmStagedElements = []
    # bf16 conversion woven across consecutive stores (see _bf16StoreWeaveStores): the stores of a
    # group wait in wovenTails for the conversion of the whole group.
    wovenStores = self._bf16StoreWeaveStores(is16bitSubtile, tdmStore)
    wovenDest, wovenSrc, wovenTails, wovenOuter = [], [], [], None
    for elementIdx in range(0, len(self.batchElements)):
      element = self.batchElements[elementIdx]
      self._emitPlsinStageBoundary(module, element)
      addrCalc: AddrCalculation = self.ss.elementAddr[elementIdx]
      addr = addrCalc.addrDVgpr
      dataE = self.ss.elementDataE[elementIdx]
      dataGate = self.ss.elementDataGate[elementIdx] if self.ss.emitGateResidual else 0
      dataBias = self.ss.elementDataBias[elementIdx]
      dataScaleAVec = self.ss.elementDataScaleAVec[elementIdx]
      dataScaleBVec = self.ss.elementDataScaleBVec[elementIdx]
      dataScaleAlphaVec = self.ss.elementDataScaleAlphaVec[elementIdx]
      mask = self.ss.elementMask[elementIdx]
      vc0 = element[3]

      # When skipRearrangement is True:
      # - Data is at WMMA output (v[0:N]), not at elementSumIdx (v[144:N])
      # - Store should read from WMMA output directly
      # Note: Beta paths need the rearrangement because they load C and compute rC = alpha*rC + beta*C
      #
      # skipRearrangement requires elementSumIdx to be contiguous so that
      # (elementSumIdx[i] - elementSumIdx[0]) == i.  When checkOutAligned
      # returns non-contiguous blocks (gaps in the pool), the relative offset
      # no longer matches the sequential MFMA output layout, causing stores
      # to read from wrong VGPRs.
      esIdx = self.ss.elementSumIdx
      contiguous = all(esIdx[i] - esIdx[0] == i for i in range(len(esIdx)))
      if self.skipRearrangement and contiguous:
        sumIdx = esIdx[elementIdx] - esIdx[0]
      else:
        sumIdx = self.ss.elementSumIdx[elementIdx]

      # CompactLoopStore look-ahead override for this store loop (see
      # _lookaheadRowInc). Separate for-loop pass from the _prolog one, so it is
      # recomputed here.
      _emitOverrideRows = self._lookaheadRowInc(elementIdx)

      # print(str(element)+" rowInc="+str(addrCalc.rowInc))
      # Already write wave column block into LDS
      # Now read lds data back to registers and write to global memroy
      if self.kernel["_GlobalAccumulation"] != "MultipleBufferSingleKernel":
        if self.ss.optSrdIncForRow and (addrCalc.rowInc or (self.kernel["CompactLoopStore"] and elementIdx == 0 and self.batchIdx == 0)) and self.storeRemap > 0:
          module.addComment1("StoreRemap: shift coord1 address")
          if self.kernel["ProblemType"]["UseE"] and (self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1):
            # TODO Check if works with StreamK
            printExit("Use E does not support StoreRemapVectorWidth if GSU == 1.")
            # module.add(addrCalc.incrementToNextRow(self.kernel, "E", self.ss, self.tmpS01, isCompute=True))
          module.add(addrCalc.incrementToNextRow(self.kernel, "D", self.ss, self.tmpS01, forceinitrow0=1, overrideAfterPrimerRows=_emitOverrideRows))

          # CLS delayed primer: apply primed rows, then store the next look-ahead.
          if self.kernel["CompactLoopStore"] and _emitOverrideRows:
            module.add(VAddU32(vgpr(self.parentWriter.vgprs.storeRemapCoord1), vgpr(self.parentWriter.vgprs.storeRemapCoord1), vgpr(self.CompactLoopStoreVgpr), "shift storeRemap coord1"))
            module.add(VMovB32(vgpr(self.CompactLoopStoreVgpr), _emitOverrideRows, comment="set shift rows"))
          else:
            module.add(VMovB32(vgpr(self.tmpVgpr), addrCalc.rowInc, comment="set shift rows"))
            module.add(VAddU32(vgpr(self.parentWriter.vgprs.storeRemapCoord1), vgpr(self.parentWriter.vgprs.storeRemapCoord1), vgpr(self.tmpVgpr), "shift storeRemap coord1"))

      # When stores are interleaved (GLS=0) with subtile NonEdge guards, the
      # M-guard branch for the last store in N-group K targets the N-group end
      # label.  That label must be placed BEFORE the beta*C fmacs for N-group K+1,
      # otherwise the M-guard branch skips the fmacs and the next N-group stores zeros.
      if isSubtileNonEdge and not self.kernel["GroupLoadStore"]:
        blockIdxN = element[0]
        # The N-group skip label is an M-guard cbranch target and MUST land in the
        # same module as the stores. For the 16bit paired-subtile path the stores are
        # collected into storeCode (emitted at the end); routing the label + deferred
        # SrdD increment into `module` here would place them before all of storeCode,
        # so a ragged-M guard branch jumps backwards past the stores -> hang. Co-locate
        # the label + increment with the stores (Stage-14 peel ragged-M hang fix).
        _ngTarget = storeCode if groupSubtileStores else module
        if blockIdxN != self._subtilePrevBlockIdxN and self._subtileNGroupSkipLabel is not None:
          _ngTarget.add(self._subtileNGroupSkipLabel)
          self._subtileNGroupSkipLabel = None
          self._emitOrDeferSrdDInc(_ngTarget)

      if elementIdx in self._alphaPerElement:
        module.add(self._alphaPerElement.pop(elementIdx))

      # apply in-bounds exec mask
      if self.edge and not self.kernel["BufferStore"]:
        module.add(self.getEdgeMovInstType()(EXEC(), sgpr(mask, self.laneSGPRC), "sgprs -> exec"))

      if interleaveStoreVmcnt:
        waitcntInst = self.globalStoreWait(elementIdx, waitCnter, vlcntTotalIssued, dscntTotalIssued, True)
        if waitcntInst:
          module.addSpaceLine()
          module.add(waitcntInst)

      def applyScaleVec(vecModule, addressStr, dataScaleVec, factorDim, isGlobal=True):
        if not self.beta and not self.applyAlpha: # case for beta-0 and alpha == 1,(OptNLL)
          if (self.kernel["ProblemType"]["DestDataType"].isInt8() or self.kernel["ProblemType"]["DestDataType"].isInt32() or \
              (self.kernel["ProblemType"]["DataType"].isInt8() and self.kernel["ProblemType"]["DestDataType"].isHalf()) or \
              (self.kernel["ProblemType"]["DataType"].isInt8() and self.kernel["ProblemType"]["DestDataType"].isBFloat16())) and \
            self.kernel["ProblemType"]["ComputeDataType"].isSingle():
            module.add(convertData(self.gwvw, self.ss.elementSumIdx[elementIdx], cvtType=CvtType.CVT_I32_to_F32, \
                                        inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu))

        if self.kernel["ProblemType"]["ComputeDataType"].isSingle():
          maskConst = 1.0
        elif self.kernel["ProblemType"]["ComputeDataType"].isInt32():
          maskConst = 1

        gwvw = 1 if factorDim else self.gwvw
        if isGlobal:
          vecModule.add(self.parentWriter.vecSrdNonNullMask(addressStr, self.parentWriter.states.laneSGPRCount))
          for vi2 in range(0, gwvw):
            vecModule.add(VCndMaskB32(
              dst=vgpr(dataScaleVec + vi2), \
              src1=vgpr(dataScaleVec + vi2), \
              src0=maskConst, \
              src2=sgpr("Address%s"%addressStr, self.parentWriter.states.laneSGPRCount), \
              comment="1. mul 1 if 0"))
        if factorDim and self.gwvw > 1:
          vecModule.add(VMovB32(dst=vgpr(dataScaleVec+1), src=vgpr(dataScaleVec), comment="copy data%s to data%s+1"%(addressStr, addressStr)))

        for vi in range(0, self.gwvw):
          inputScaleVecVgpr = dataScaleVec + (0 if factorDim else vi)
          sumIdxV   = self.ss.elementSumIdx[elementIdx] + vi
          if self.kernel["ProblemType"]["ComputeDataType"].isSingle():
            vgprIdx = sumIdxV - self.parentWriter.states.c.startVgprValu
            # Generate single f32 code if edge is detected.
            if ((vi + 1) == self.gwvw) and ((self.gwvw % 2) == 1):
              vecModule.add(VMulF32(dst=vgpr("ValuC+%d"%vgprIdx), src0=vgpr(inputScaleVecVgpr), src1=vgpr("ValuC+%d"%vgprIdx), comment="*= %sVMul"%addressStr ))
            # Original packed route
            elif vi%2 == 1:
              assert (self.gwvw % 2 == 0)
            else:
              vecModule.add(VMulPKF32(dst=vgpr("ValuC+%d"%vgprIdx, 2), src0=vgpr(inputScaleVecVgpr, 2), src1=vgpr("ValuC+%d"%vgprIdx, 2), comment="*= %sVMulPK(%d)(%d)"%(addressStr, dataScaleVec,vi)))
          elif self.kernel["ProblemType"]["ComputeDataType"].isInt32():
            vgprIdx = sumIdxV - self.parentWriter.states.c.startVgprValu
            # Generate single i32 code if edge is detected.
            if ((vi + 1) == self.gwvw) and ((self.gwvw % 2) == 1):
              vecModule.add(VMulLOU32(dst=vgpr("ValuC+%d"%vgprIdx), src0=vgpr(inputScaleVecVgpr), src1=vgpr("ValuC+%d"%vgprIdx), comment="*= %sVMul"%addressStr ))
            elif vi%2 == 1:
              assert (self.gwvw % 2 == 0)
            else:
              vecModule.add(VMulLOU32(dst=vgpr("ValuC+%d"%vgprIdx), src0=vgpr(inputScaleVecVgpr), src1=vgpr("ValuC+%d"%vgprIdx), comment="*= %sVMulPK(%d)(%d)"%(addressStr, dataScaleAlphaVec,vi)))
              vecModule.add(VMulLOU32(dst=vgpr("ValuC+%d"%(vgprIdx+1)), src0=vgpr(inputScaleVecVgpr+1), src1=vgpr("ValuC+%d"%(vgprIdx+1)), comment="*= %sVMulPK(%d)(%d)"%(addressStr, dataScaleAlphaVec,vi)))
          else:
            raise RuntimeError("Unsupported %s compute data type %s."%(addressStr, str(self.kernel["ProblemType"]["ComputeDataType"])))

      isSingleKernel = ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel") or isPersistent(self.kernel)

      # Weave + ValuC-rewriting epilogue: the per-pair accvgpr_read is normally sunk
      # into Phase1 at the paired-store site, but the epilogue below rewrites ValuC,
      # so the read must precede it. Pop this element's read (with pair readiness)
      # here; the store site skips its pop when _weaveReadBeforeEpilogue is set.
      if getattr(self, "_weaveReadBeforeEpilogue", False) and is16bitSubtile:
        self._weaveReadForEpilogue(module, elementIdx)

      scaleAVecModule = Module("ScaleAVecModule")
      scaleBVecModule = Module("ScaleBVecModule")
      if (self.kernel["ProblemType"]["UseScaleAB"] == "Vector") and isSingleKernel:
        applyScaleVec(scaleAVecModule, "ScaleA", dataScaleAVec, 0, isGlobal=False)
        applyScaleVec(scaleBVecModule, "ScaleB", dataScaleBVec, 1, isGlobal=False)
      module.add(scaleAVecModule)
      module.add(scaleBVecModule)

      scaleAlphaVecModule = Module("scaleAlphaVecModule")
      if self.kernel["ProblemType"]["UseScaleAlphaVec"] and isSingleKernel \
          and not self.parentWriter._plsinFusedSkipEpilogueMul():
        applyScaleVec(scaleAlphaVecModule, "ScaleAlphaVec", dataScaleAlphaVec, self.factorDim, isGlobal=False)
      module.add(scaleAlphaVecModule)

      if self.beta:
        module.add(self._addSumAlphaWithCBeta(self.kernel, self.ss, self.gwvw, elementIdx, vc0, self.tmpVgpr, self.cvtVgprStruct))
      elif ((self.parentWriter.states.useBias == DataDirection.READ) or self.kernel["ActivationFuncCall"]) and not self.applyAlpha \
        and not ( self.kernel["ProblemType"]["UseScaleAlphaVec"] and isSingleKernel): # case of alpha=1 and beta=0
        if (self.kernel["ProblemType"]["DestDataType"].isInt8() or self.kernel["ProblemType"]["DestDataType"].isInt32() or \
            (self.kernel["ProblemType"]["DataType"].isInt8() and self.kernel["ProblemType"]["DestDataType"].isHalf()) or \
            (self.kernel["ProblemType"]["DataType"].isInt8() and self.kernel["ProblemType"]["DestDataType"].isBFloat16())) and \
           self.kernel["ProblemType"]["ComputeDataType"].isSingle():
          module.add(convertData(self.gwvw, self.ss.elementSumIdx[elementIdx], cvtType=CvtType.CVT_I32_to_F32, \
                                      inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu))

      # Add bias
      mergeActFuncCall = False
      if self.parentWriter.states.useBias == DataDirection.READ \
          and not self.parentWriter._plsinFusedSkipBias(self.kernel):
        if activationCDataType == self.kernel["ProblemType"]["ComputeDataType"] and self.kernel["ActivationFuncCall"]:
          mergeActFuncCall = True
        if (self.kernel["ProblemType"]["Gradient"] and self.kernel["ProblemType"]["ActivationType"] != 'none' and self.kernel["ProblemType"]["UseE"]) and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
          mergeActFuncCall = False

        if self.factorDim and self.gwvw > 1:
          module.add(VMovB32(dst=vgpr(dataBias+1), src=vgpr(dataBias), comment="copy dataBias to dataBIas+1"))

        for vi in range(0, self.gwvw):
          inputVgpr = dataBias + + (0 if self.factorDim else vi)
          sumIdxV   = self.ss.elementSumIdx[elementIdx] + vi
          if self.kernel["ProblemType"]["ComputeDataType"].isSingle():
            vgprIdx = sumIdxV - self.parentWriter.states.c.startVgprValu
            vgprDst = (self.activationSetPCStruct.vgprActCopy + vi) if mergeActFuncCall else "ValuC+%d"%vgprIdx
            # Generate single f32 code if edge is detected.
            if ((vi + 1) == self.gwvw) and ((self.gwvw % 2) == 1):
              module.add(VAddF32(dst=vgpr(vgprDst), src0=vgpr(inputVgpr), src1=vgpr("ValuC+%d"%vgprIdx), \
                                 comment="C += bias"))

            # Original packed route
            elif vi%2 == 1:
              assert (self.gwvw % 2 == 0)
            else:
              module.add(VAddPKF32(dst=vgpr(vgprDst, 2), src0=vgpr(inputVgpr, 2), \
                                   src1=vgpr("ValuC+%d"%vgprIdx, 2), comment="C += bias"))
          else:
            raise RuntimeError("Unsupported bias compute data type %s."%str(self.kernel["ProblemType"]["ComputeDataType"]))

      # Gate Residual: acc = gate*acc + gate. Built here but DEFERRED — added after
      # activation+scaleD (see module.add(gateModule) below), on the f32 ValuC.
      gateModule = Module("Empty GateResidual")
      if self.ss.emitGateResidual and \
         (self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1 or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel"):
        # TODO: I8 input (int32 compute) — needs int32 acc -> cvt f32 -> FMA ->
        # saturate-cast. Not supported yet; reject below.
        if not self.kernel["ProblemType"]["ComputeDataType"].isSingle():
          raise RuntimeError(
              "GateResidual currently requires ComputeDataType=f32 (HPA); got %s" %
              str(self.kernel["ProblemType"]["ComputeDataType"]))

        gateList = list(self.kernel["ProblemType"].get("GateResidualDataTypeList", []))
        if not gateList:
          # Default fallback: use DestDataType as the gate dtype.
          gateList = [self.kernel["ProblemType"]["DestDataType"]]

        def _emit_gate_fma():
          """Concrete G1 body: ValuC = gate*ValuC + gate."""
          fmaMod = Module("GateFMA")
          for vi in range(0, self.gwvw):
            sumIdxV = self.ss.elementSumIdx[elementIdx] + vi
            vgprIdx = sumIdxV - self.parentWriter.states.c.startVgprValu
            if ((vi + 1) == self.gwvw) and ((self.gwvw % 2) == 1):
              fmaMod.add(VFmaF32(dst=vgpr("ValuC+%d"%vgprIdx), src0=vgpr(dataGate + vi),
                src1=vgpr("ValuC+%d"%vgprIdx), src2=vgpr(dataGate + vi),
                comment="GateResidual: acc = gate*acc + gate (vi=%d)"%vi))
            elif vi % 2 == 1:
              assert (self.gwvw % 2 == 0)
            else:
              fmaMod.add(VFmaPKF32(dst=vgpr("ValuC+%d"%vgprIdx, 2), src0=vgpr(dataGate + vi, 2),
                src1=vgpr("ValuC+%d"%vgprIdx, 2), src2=vgpr(dataGate + vi, 2),
                comment="GateResidual packed: acc = gate*acc + gate (vi=%d,%d)"%(vi, vi+1)))
          return fmaMod

        if len(gateList) == 1:
          gateModule.add(self._emitGateCvt(dataGate, gateList[0]))
          gateModule.add(_emit_gate_fma())
        else:
          gateModule.add(_emit_gate_fma())

      if (self.kernel["ProblemType"]["UseE"] and not self.kernel["ProblemType"]["Gradient"]) and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
        vgprIdx   = self.ss.elementSumIdx[elementIdx] - self.parentWriter.states.c.startVgprValu
        vgprDst   = self.activationSetPCStruct.vgprActCopy if mergeActFuncCall else vgprIdx
        prefixStr = "" if mergeActFuncCall else "ValuC+"
        prefixOffset = 0 if mergeActFuncCall else self.parentWriter.states.c.startVgprValu
        # Packdata if needed
        tmpVgpr = self.tmpVgpr
        if mergeActFuncCall:
          tmpVgpr += self.gwvw * self.kernel["ProblemType"]["ComputeDataType"].numRegisters()
        if self.kernel["ProblemType"]["ComputeDataType"].isSingle():
          if self.kernel["ProblemType"]["DataTypeE"].isHalf():
            packdata = PackData_F16()
            module.add(packdata(self.gwvw, tmpVgpr, vgprDst, tmpVgpr=tmpVgpr, inputPrefix=prefixStr, prefixOffset=prefixOffset))
            vgprDst = tmpVgpr
          elif self.kernel["ProblemType"]["DataTypeE"].isBFloat16():
            packdata = PackData_BF16()
            module.add(packdata(self.gwvw, tmpVgpr, vgprDst, self.cvtVgprStruct, self.tmpS01, self.laneSGPRC,
                                tmpVgpr=tmpVgpr, inputPrefix=prefixStr, prefixOffset=prefixOffset))
            vgprDst = tmpVgpr
          elif self.kernel["ProblemType"]["DataTypeE"].isSingle():
            if not mergeActFuncCall:
              vgprDst = "ValuC+%d" % vgprDst
          elif self.kernel["ProblemType"]["DataTypeE"].isFloat8():
            packdata = PackData_FLOAT8()
            module.add(packdata(self.gwvw, tmpVgpr, vgprDst, self.cvtVgprStruct, self.tmpS01, self.laneSGPRC,
                                inputPrefix=prefixStr, prefixOffset=prefixOffset))
            vgprDst = tmpVgpr
          elif self.kernel["ProblemType"]["DataTypeE"].isFloat8_fnuz():
            packdata = PackData_FLOAT8_fnuz()
            module.add(packdata(self.gwvw, tmpVgpr, vgprDst, self.cvtVgprStruct, self.tmpS01, self.laneSGPRC,
                                inputPrefix=prefixStr, prefixOffset=prefixOffset))
            vgprDst = tmpVgpr
          else:
            printExit("Unsupport type for E output. (%s)"%self.kernel["ProblemType"]["DataTypeE"].toEnum())
        else:
          printExit("Unsupport compute type for E output. (%s)"%self.kernel["ProblemType"]["ComputeDataType"].toEnum())

        module.add(self.parentWriter.addStore(self.kernel, self.ss, 'E', addrCalc, vgprDst, self.tmpS01, self.edge,
                                              elementIdx=elementIdx, batchIdx=self.batchIdx,
                                              overrideAfterPrimerRows=_emitOverrideRows, comment="store E"))
        if self.parentWriter.states.bpeE * self.gwvw > 8:
          module.add(SNop(1, "2 wait states required when next inst writes vgprs held by previous dwordx3/x4 store inst"))

      SaturateTypeInt8 = SaturateCastType.NORMAL

      gradientCvtModule = Module("gradientCvtModule")
      if (self.kernel["ProblemType"]["UseE"] and self.kernel["ProblemType"]["Gradient"]) and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
        loadOffset = int((self.kernel["ProblemType"]["ComputeDataType"].numRegisters() - self.kernel["ProblemType"]["DataTypeE"].numRegisters()) * self.ss.cfg.gwvw)
        if activationCDataType != self.kernel["ProblemType"]["DataTypeE"]:
          if activationCDataType.isSingle() and self.kernel["ProblemType"]["DataTypeE"].isHalf():
            for vi in range(0, self.gwvw):
              dataEV  = dataE + vi
              dataEV2 = dataE + vi // 2
              selectbit = HighBitSel.LOW if (vc0 if self.gwvw == 1 else vi) % 2 == 0 else HighBitSel.HIGH
              gradientCvtModule.add(ECvtF16toF32(dst=vgpr(dataEV), src=vgpr(dataEV2+loadOffset), sel=selectbit, comment="gwvw %d, elementIdx %d"%(self.gwvw, elementIdx)))
          elif activationCDataType.isSingle() and self.kernel["ProblemType"]["DataTypeE"].isBFloat16():
            for vi in range(0, self.gwvw):
              dataEV  = dataE + vi
              dataEV2 = dataE + vi // 2
              # Consider bf16 without packing (gwvw==1)
              # TODO: check correctness for gfx950
              selectWord = 0 if (self.gwvw != 1 and vi % 2 == 0) or (self.gwvw == 1) else 1
              module.add(VCvtBF16toFP32(dst=vgpr(dataEV), src=vgpr(dataEV2+loadOffset), vgprMask=vgpr(self.cvtVgprStruct.vgprBf16Mask), vi=(selectWord), comment="gwvw %d, elementIdx %d"%(self.gwvw, elementIdx)))
          else:
            printExit("[Gradient input] Unsupported conversion.")

      # Activation
      activationModule = None
      isActivationInsertAfter = False
      if self.kernel["ProblemType"]["Gradient"] and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
        gradientInput = dataE
        enableValuC   = False
      else:
        gradientInput = self.ss.elementSumIdx[elementIdx]
        enableValuC   = True
        if self.kernel["LocalSplitU"] > 1:
          # When LSU > 1, the VGPRs are from LSU output.
          # the elementSumIdx has indicated the VGPRs from LSU.
          # Don't use the ValuC prefix here.
          enableValuC = False
        # gradientInput is an absolute vgpr index (= elementSumIdx). The
        # ActivationFuncCall/copyData and getActivationDestDataType consumers below
        # address it directly as an absolute vgpr, so keep it absolute here. Only
        # getActivationActivationComputeType() uses the "ValuC+N" relative namespace
        # (when enableValuC is set); that startVgprValu offset is applied at its
        # call site below.
      if self.kernel["ActivationFuncCall"]:
        if (activationCDataType == self.kernel["ProblemType"]["DestDataType"]) and \
          (activationCDataType != self.kernel["ProblemType"]["ComputeDataType"]) and ((self.kernel["ProblemType"]["UseScaleCD"] == False) or (self.kernel["ProblemType"]["UseScaleAlphaVec"] == False)):
          isActivationInsertAfter = True
        activationModule = Module("ActivationFuncCall")
        if (not mergeActFuncCall) and (not isActivationInsertAfter):
          activationModule.appendModule (copyData(activationCDataType, gradientInput, self.gwvw, \
            self.activationSetPCStruct.vgprActCopy))
        swappc = SSwapPCB64(dst=sgpr(self.activationSetPCStruct.sgprOffsetBack, 2), \
          src=sgpr(self.activationSetPCStruct.sgprOffsetActivation, 2))
        calleeLabelsByGwvw = getattr(self.activationSetPCStruct, "calleeLabelsByGwvw", None)
        if calleeLabelsByGwvw:
          calleeFuncs = list(calleeLabelsByGwvw.get(self.gwvw, ()))
          if calleeFuncs:
            swappc.calleeFuncs = calleeFuncs
        activationModule.add(swappc)
        activationModule.appendModule (copyData(activationCDataType, gradientInput, self.gwvw, \
          self.activationSetPCStruct.vgprActCopy, 1))
      elif self.parentWriter.insertActivationAfterPacked(self.kernel, self.activationTypeStr) and (self.kernel["ProblemType"]["UseScaleAlphaVec"] == False):
        isActivationInsertAfter = True
        activationModule = self.parentWriter.getActivationDestDataType(self.kernel, self.activation, \
          self.activationTypeStr, self.gwvw, gradientInput , gradientInput, self.tmpVgpr, self.tmpSgpr)
      else:
        satInt8 = False
        if self.kernel["ProblemType"]["DestDataType"].isInt8():
          if (self.activationTypeStr == 'abs') or (self.activationTypeStr == 'relu'):
            SaturateTypeInt8 = SaturateCastType.DO_NOTHING
            satInt8 = True
        # getActivationActivationComputeType emits on the "ValuC+N" relative
        # register namespace when enableValuC is set, so make its input index
        # relative to startVgprValu. The offset is scoped to this consumer only;
        # the absolute-vgpr consumers above are left untouched.
        actComputeInput = gradientInput
        if enableValuC:
          actComputeInput = gradientInput - self.parentWriter.states.c.startVgprValu
        activationModule = self.parentWriter.getActivationActivationComputeType(self.kernel, self.activation, \
          self.activationTypeStr, self.gwvw, actComputeInput, actComputeInput, self.tmpVgpr, self.tmpSgpr, satInt8, enableValuC)
      # Add C *= GradientAct
      if self.kernel["ProblemType"]["ActivationType"] != 'none' and self.kernel["ProblemType"]["Gradient"] and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
        if isActivationInsertAfter:
          assert 0, "Gradient does not support isActivationInsertAfter."
        for vi in range(0, self.gwvw):
          sumIdxV = self.ss.elementSumIdx[elementIdx] + vi
          dataEV  = dataE + vi
          if self.kernel["ProblemType"]["ComputeDataType"].isSingle():
            vgprIdx = sumIdxV - self.parentWriter.states.c.startVgprValu
            # Generate single f32 code if edge is detected.
            if ((vi + 1) == self.gwvw) and ((self.gwvw % 2) == 1):
              activationModule.add(VMulF32(dst=vgpr("ValuC+%d"%vgprIdx), src0=vgpr("ValuC+%d"%vgprIdx), src1=vgpr(dataEV), comment="C *= GradAct"))
            # Original packed route
            elif vi%2 == 1:
              assert (self.gwvw % 2 == 0)
            else:
              activationModule.add(VMulPKF32(dst=vgpr("ValuC+%d"%vgprIdx, 2), src0=vgpr("ValuC+%d"%vgprIdx, 2), src1=vgpr(dataEV, 2), comment="C *= GradAct"))
          else:
            assert 0, "Unsupported gradient type"

      scaleDModule = Module("Empty scaleDModule")
      if self.kernel["ProblemType"]["OutputAmaxD"] and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
        # Amax describes the computed result before ScaleD and destination
        # conversion. Accumulate every scalar, including packed-store lanes,
        # even when the caller does not use C/D scaling.
        for vi in range(0, self.gwvw):
          vgprIdx = self.ss.elementSumIdx[elementIdx] + vi - self.parentWriter.states.c.startVgprValu
          if self.edge:
            activationModule.add(VCmpEQU32(dst=VCC(), src0="BufferOOB", src1=vgpr(addrCalc.addrDVgpr), comment=""))
            activationModule.add(VCndMaskB32(dst=vgpr("AmaxOutB"), src0=vgpr("ValuC+%d"%vgprIdx), src1=0, src2=VCC(), comment="Zero out-of-bounds amax input"))
            activationModule.add(VMaxF32(dst=vgpr("AmaxOut"), src0=vgpr("AmaxOut"), src1=vgpr("AmaxOutB", isAbs=True), comment="absmax"))
          else:
            activationModule.add(VMaxF32(dst=vgpr("AmaxOut"), src0=vgpr("AmaxOut"), src1=vgpr("ValuC+%d"%vgprIdx, isAbs=True), comment="absmax"))
      if self.kernel["ProblemType"]["UseScaleCD"] and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
        for vi in range(0, self.gwvw):
          sumIdxV = self.ss.elementSumIdx[elementIdx] + vi
          if self.kernel["ProblemType"]["ComputeDataType"].isSingle():
            vgprIdx = sumIdxV - self.parentWriter.states.c.startVgprValu
            # Generate single f32 code if edge is detected.
            if ((vi + 1) == self.gwvw) and ((self.gwvw % 2) == 1):
              activationModule.add(VMulF32(dst=vgpr("ValuC+%d"%vgprIdx), src0=vgpr("ValuC+%d"%vgprIdx), src1=sgpr("ScaleD"), comment="result *= ScaleD"))
            # Original packed route
            elif vi%2 == 1:
              assert (self.gwvw % 2 == 0)
            else:
              activationModule.add(VMulPKF32(dst=vgpr("ValuC+%d"%vgprIdx, 2), src0=vgpr("ValuC+%d"%vgprIdx, 2), src1=sgpr("ScaleD", 2), vop3=VOP3PModifiers(op_sel_hi=[1,0,1]), comment="result *= ScaleD"))
          else:
            assert 0, "Unsupported scaleD type"


      # pack stores, beta and non-beta reach here:
      packModule = Module("Empty pack module")
      convertModule = Module("Empty convert module")
      wovenThis = False
      if self.needsAccumToDestConversion:
        if self.kernel["ActivationFuncCall"] and activationCDataType == self.kernel["ProblemType"]["DestDataType"]:
          destIdx = self.activationSetPCStruct.vgprActCopy
        else:
          destIdx = self.ss.elementSumIdx[elementIdx]
        packTmpS01 = self._epilogScratchSgpr(self.laneSGPRC)
        if self.kernel["ProblemType"]["DestDataType"].isHalf():
          # For UseSubtileImpl non-edge: paired dwordx4 path handles packing in _emit16bitSubtilePairedStore.
          if not is16bitSubtile:
            packModule = self.packdata(self.gwvw, destIdx, self.ss.elementSumIdx[elementIdx], inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu)
        elif self.kernel["ProblemType"]["DestDataType"].isLowPrecisionComplex():
          packModule = self.packdata(self.gwvw, destIdx, self.ss.elementSumIdx[elementIdx],
                                     inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu)
        elif self.kernel["ProblemType"]["DestDataType"].isBFloat16():
          # For UseSubtileImpl non-edge: paired dwordx4 path handles packing in _emit16bitSubtilePairedStore.
          if not is16bitSubtile:
            # Woven: the conversion is emitted for the whole group once its last element gets here.
            # Needs the element converted in place (not in the activation's shared register) and
            # before its store with nothing in between.
            # A group opens only if the temporaries are free now, so a store with none keeps its
            # conversion and its place.
            wovenThis = (wovenStores > 1 and not isActivationInsertAfter
                         and destIdx == self.ss.elementSumIdx[elementIdx]
                         and (bool(wovenTails) or self._bf16TempsFree()))
            if wovenThis:
              wovenDest.append(destIdx)
              wovenSrc.append(self.ss.elementSumIdx[elementIdx])
            else:
              # a store of two or more elements interleaves them if the temporaries are free
              bf16Struct, bf16Temps = self._bf16BorrowTemps() if self.gwvw > 1 else (self.cvtVgprStruct, None)
              packModule = self.packdata(self.gwvw, destIdx, self.ss.elementSumIdx[elementIdx], bf16CVTVgprStruct=bf16Struct,
                                         tmpS01=packTmpS01, laneSGPRC=self.laneSGPRC, inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu)
              self._bf16ReturnTemps(bf16Temps)
        elif self.kernel["ProblemType"]["DestDataType"].isAnyFloat8():
          if self.kernel["ProblemType"]["StochasticRounding"]:
            packModule = self.packdata(self.gwvw, destIdx, self.ss.elementSumIdx[elementIdx], fp8CVTVgprStruct=self.cvtVgprStruct, \
                                       tmpS01=packTmpS01, laneSGPRC=self.laneSGPRC, vgprTmp=vgprRND, inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu, alphaScale=1.0)
          else:
            packModule = self.packdata(self.gwvw, destIdx, self.ss.elementSumIdx[elementIdx], fp8CVTVgprStruct=self.cvtVgprStruct, \
                                       tmpS01=packTmpS01, laneSGPRC=self.laneSGPRC, inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu)
        elif self.kernel["ProblemType"]["DestDataType"].isAnyBFloat8():
          # TODO: BF8 stochastic rounding is not yet supported here.
          #       VCvtSRF32toBF8 instruction exists but stochasticRoundingCvt() only emits VCvtSRF32toFP8.
          #       To support BF8 SR: add SR branch here, generalize stochasticRoundingCvt() to accept bf8CVTVgprStruct,
          #       and select VCvtSRF32toBF8 based on DestDataType.
          packModule = self.packdata(self.gwvw, destIdx, self.ss.elementSumIdx[elementIdx], bf8CVTVgprStruct=self.cvtVgprStruct, \
                                     tmpS01=packTmpS01, laneSGPRC=self.laneSGPRC, inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu)
        elif self.kernel["ProblemType"]["DestDataType"].isInt32():
          if self.kernel["ProblemType"]["ComputeDataType"].isSingle() and ((self.parentWriter.states.useBias == DataDirection.READ) or self.kernel["ActivationFuncCall"] or self.applyAlpha or self.beta):
            convertModule = convertData(self.gwvw, self.ss.elementSumIdx[elementIdx], cvtType=CvtType.CVT_F32_to_I32, \
                                        inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu)
        elif self.kernel["ProblemType"]["DestDataType"].isInt8():
          if self.kernel["ProblemType"]["ComputeDataType"].isSingle() and ((self.parentWriter.states.useBias == DataDirection.READ) or self.kernel["ActivationFuncCall"] or self.applyAlpha or self.beta):
            convertModule = convertData(self.gwvw, self.ss.elementSumIdx[elementIdx], cvtType=CvtType.CVT_F32_to_I32, roundType=RoundType.ROUND_TO_NEAREST_EVEN, \
                                        inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu)
          packModule = self.packdata(self.gwvw, destIdx, self.ss.elementSumIdx[elementIdx], self.cvtVgprStruct, packTmpS01,
                                     SaturateTypeInt8=SaturateTypeInt8, inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu)
        self._epilogScratchFree(packTmpS01)

      if self.parentWriter.states.asmCaps["HasWMMA_V1"] and self.kernel["EnableMatrixInstruction"] and self.kernel["ProblemType"]["DestDataType"].isHalf() and (not self.kernel["ProblemType"]["HighPrecisionAccumulate"]):
        for vi in range(0, self.gwvw):
          sumIdxV = self.ss.elementSumIdx[elementIdx] + vi
          if vi%2 == 1:
            formatVgpr = formatting(sumIdxV, "ValuC+", self.parentWriter.states.c.startVgprValu)
            d = self.ss.elementSumIdx[elementIdx] + vi//2
            dVgpr = formatting(d, "ValuC+", self.parentWriter.states.c.startVgprValu)
            packModule.add(VPackF16toB32(dst=vgpr(dVgpr), src0=vgpr(formatting(sumIdxV-1, "ValuC+", self.parentWriter.states.c.startVgprValu)), src1=vgpr(formatVgpr), \
                          comment="Pack with neighbor"))

      if self.kernel["ExpertSchedulingMode"] > 0:
        if self.kernel["GroupLoadStore"] or tdmStore:
          needStoreWaitAlu = True
        else:
          packModule.add(SWaitAlu(va_vdst=0, comment="wait for writes to complete"))

      biasReductionModule = Module("biasReductionModule")
      if self.storeBiasD == 1:
        vgprIdx = self.ss.elementSumIdx[elementIdx] - self.parentWriter.states.c.startVgprValu
        biasReductionModule.add(self.parentWriter.addStore(self.kernel, self.ss, 'Bias', addrCalc, "ValuC+%d"%vgprIdx, self.tmpS01, self.edge, comment="store Bias"))

      if isActivationInsertAfter:
        if self.ss.emitGateResidual and \
           (self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1 or self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel"):
          raise RuntimeError(
              "GateResidual is not supported with isActivationInsertAfter "
              "(activation applied after pack on dest-dtype value).")
        module.add(convertModule)
        module.add(packModule)
        module.add(gradientCvtModule)
        module.add(activationModule)
      else:
        module.add(gradientCvtModule)
        module.add(activationModule)
        module.add(scaleDModule)
        module.add(biasReductionModule)
        module.add(gateModule)
        module.add(convertModule)
        module.add(packModule)

      if wovenThis:
        wovenOuter = module
        module = Module("wovenStoreTail")
        wovenTails.append(module)

      if not self.storeRemap:
        # 16bit UseSubtileImpl non-edge: emit paired dwordx4 stores combining sba=0
        # with sba=1 subtile data into one buffer_store_dwordx4.  Works for both
        # bf16 and fp16 HPA output types.
        #
        # UseSubtileImpl splits MIWaveTile[0] into two subtile groups:
        #   sba=0 owns even tt0 values (0, 2, 4, ...)
        #   sba=1 owns odd  tt0 values (1, 3, 5, ...)
        # The element list interleaves them as consecutive (even, odd) tt0 pairs:
        #   element 0: tt0=0 (sba=0)
        #   element 1: tt0=1 (sba=1)   <- pair with element 0
        #   element 2: tt0=2 (sba=0)   (if MIWaveTile[0]>2)
        #   ...
        # Pairing key: tt0 % 2 — even tt0 is sba=0, odd tt0 is sba=1.
        # Lever 1 (SubtileBf16EpilogueOpt Stage2): route 16bit subtile stores into the
        # separate `storeCode` module so the whole store body can be wrapped by an interior
        # fast-path peel (guard-free/mask-free) selected at runtime below.
        # In the full-tile PLSIN weave, keep each pair's reads, epilogue and store
        # in one runtime stream. Routing stores to the deferred storeCode module
        # would place an entire batch of accvgpr reads before the first MFMA gap;
        # then a producer woven into that gap would execute after its consumer.
        # Guarded/post-loop stores retain the deferred module used by the interior
        # peel and GroupLoadStore machinery.
        inlineFusedWeave = (is16bitSubtile and self._weaveMode
                            and self._fusedFullTileNoGuards())
        storeCodeModule = module if inlineFusedWeave else \
                          (storeCode if (self.kernel["GroupLoadStore"] or groupSubtileStores) else module)
        if is16bitSubtile:
          tt0 = element[1]  # d0: thread-tile index along M
          # Epilogue (bias/activation) is applied per-element in iteration order.
          # The paired store must be emitted AFTER both sba=0 and sba=1 elements have
          # had their epilogue applied, so we defer it to the sba=1 (odd tt0) iteration.
          if tt0 % 2 == 1:
            # sba=1 element (odd tt0): both sba=0 and sba=1 epilogues are done — emit paired store.
            # Find the sba=0 partner: the immediately preceding element with tt0-1.
            partnerElementIdx = elementIdx - 1
            partnerExists = (partnerElementIdx >= 0 and
                             self.batchElements[partnerElementIdx][1] == tt0 - 1)
            if partnerExists:
              # Paired dwordx4 store for (sba=0 at tt0-1, sba=1 at tt0).
              partnerAddrCalc: AddrCalculation = self.ss.elementAddr[partnerElementIdx]
              sumIdx0 = self.ss.elementSumIdx[partnerElementIdx]
              sumIdx1 = self.ss.elementSumIdx[elementIdx]
              # Weave (4d-3b): pop this pair's accvgpr reads (sba=0 then sba=1, ascending
              # elementIdx) into the store stream just ahead of Phase1 — see
              # _popSubtileAccVgprReads. Non-weave keeps the up-front batch block.
              _weavePairIdx = None
              if self._weaveMode:
                # Readiness: this pair's final accs (terminal MFMAs) MUST be issued
                # before its accvgpr_read. Emit any not-yet-issued groups up to this
                # pair (idempotent; lookahead usually issued them already, giving the
                # MFMA->acc-read latency distance).
                _weavePairIdx = self.parentWriter.states.subtileWeavePairCounter
                if not self._weaveReadBeforeEpilogue:
                  self._weaveEmitReady(storeCodeModule, _weavePairIdx)
                  storeCodeModule.add(self._popSubtileAccVgprReads(partnerElementIdx))
                  storeCodeModule.add(self._popSubtileAccVgprReads(elementIdx))
                self.parentWriter.states.subtileWeavePairCounter += 1
              prefixOffset = self.parentWriter.states.c.startVgprValu
              blockIdxN = element[0]
              # Guard with tt0-1 (lower block): skip if even the lower M-block is OOB.
              # This also handles N-group transitions.
              blockIdxM = tt0 - 1
              # Additional check: paired store needs BOTH blocks valid (MGuard > tt0).
              # When only the lower block is valid, fall through to a scalar fallback.
              # Under a full tile (fused store) both blocks are always valid, so the
              # check + scalar fallback are dead — always emit the paired store directly.
              guardMSgpr = self.parentWriter.states.subtileM32ValidBlocksSgpr

              # Guarded paired store for (tt0-1, tt0).
              skipLabel = self._emitSubtileOobGuard(storeCodeModule, blockIdxM, blockIdxN,
                                                    labelPrefix="subtile_skip_store")
              if guardMSgpr is not None and not self._fusedFullTileNoGuards():
                afterPairedLabel = Label(self.parentWriter.labels.getNameInc("subtile_after_paired"),
                                        f"after paired/fallback store tt0={tt0}")
                fallbackLabelName = self.parentWriter.labels.getNameInc("subtile_scalar_fallback")
                fallbackLabel = Label(fallbackLabelName,
                                      f"scalar fallback for d0={tt0-1} when d0={tt0} is OOB")
                storeCodeModule.add(_scmpGtU32(self.parentWriter, sgpr("SubtileMGuard"), tt0,
                                               comment=f"paired store: both M-blocks valid? (MGuard > {tt0})"))
                storeCodeModule.add(SCBranchSCC0(labelName=fallbackLabel.getLabelName(),
                                                 comment=f"only d0={tt0-1} valid -> scalar fallback"))
                if _weavePairIdx is not None and self._weaveMfmaGroups() is not None:
                  tmpStoreCode = self._emit16bitSubtilePairedStoreWoven(partnerAddrCalc, sumIdx0, sumIdx1, prefixOffset, _weavePairIdx, tt0 - 1, blockIdxM=blockIdxM, blockIdxN=blockIdxN, forceSlc=fusedA2APushPass)
                else:
                  tmpStoreCode = self._emit16bitSubtilePairedStore(partnerAddrCalc, sumIdx0, sumIdx1, prefixOffset, tt0 - 1, blockIdxM=blockIdxM, blockIdxN=blockIdxN, forceSlc=fusedA2APushPass)
                storeCodeModule.add(tmpStoreCode)
                storeCodeModule.add(SBranch(labelName=afterPairedLabel.getLabelName(),
                                            comment="skip scalar fallback"))
                storeCodeModule.add(fallbackLabel)
                tmpFallbackCode = self._emit16bitSubtileScalarStore(partnerAddrCalc, sumIdx0, prefixOffset, tt0 - 1, blockIdxM=blockIdxM, blockIdxN=blockIdxN, forceSlc=fusedA2APushPass)
                storeCodeModule.add(tmpFallbackCode)
                storeCodeModule.add(afterPairedLabel)
              else:
                if _weavePairIdx is not None and self._weaveMfmaGroups() is not None:
                  # Staggered store (FLUSH-LAST, carried across batches): emit THIS pair's prep
                  # first, then the PREVIOUS pair's deferred buffer_store after it, so that store
                  # reads a quad HELD across this pair's prep (cvt + gap MFMAs + permlane). The
                  # previous pair usually lives in the previous write batch; its store is on the
                  # writer state. If this pair would reuse the held pack quad or address slot
                  # (unleased pairs on a 1-quad ring), the hold is impossible: flush first.
                  _staggerThis = self._staggerStoreActive() and _weavePairIdx >= self._staggerStartPair()
                  _prevPending = self._pendingPhase2b if _staggerThis else None
                  if _prevPending is not None and self._staggerConflicts(_prevPending, _weavePairIdx):
                    storeCodeModule.add(self._commitPendingPhase2b())
                    _prevPending = None
                  tmpStoreCode = self._emit16bitSubtilePairedStoreWoven(partnerAddrCalc, sumIdx0, sumIdx1, prefixOffset, _weavePairIdx, tt0 - 1, blockIdxM=blockIdxM, blockIdxN=blockIdxN, forceSlc=fusedA2APushPass)
                  storeCodeModule.add(tmpStoreCode)   # prep(K); pending := K
                  if _prevPending is not None and self._cachelineAlignPartners(_prevPending, self._pendingPhase2b):
                    # Cacheline align: blend K-1 and K in place, store 1 now, store 2 stays pending.
                    storeCodeModule.add(self._emitStaggerCachelineAlign(_prevPending, self._pendingPhase2b))
                  elif _prevPending is not None:
                    storeCodeModule.add(self._commitPendingPhase2b(_prevPending))  # store(K-1) after prep(K)
                elif self._stagedCachelineAlignActive():
                  tmpStoreCode = self._emitStagedCachelineAlignPair(partnerAddrCalc, sumIdx0, sumIdx1, prefixOffset, tt0 - 1,
                                                          blockIdxM, blockIdxN, fusedA2APushPass)
                  storeCodeModule.add(tmpStoreCode)
                else:
                  tmpStoreCode = self._emit16bitSubtilePairedStore(partnerAddrCalc, sumIdx0, sumIdx1, prefixOffset, tt0 - 1, blockIdxM=blockIdxM, blockIdxN=blockIdxN, forceSlc=fusedA2APushPass)
                  storeCodeModule.add(tmpStoreCode)
              if skipLabel is not None:
                storeCodeModule.add(skipLabel)
              self.storesIssued += 1
            else:
              # sba=1 orphan (no sba=0 partner in this batch — split by batch boundary).
              # Staggered store: drain any pending deferred buffer_store first — the scalar
              # store below reuses slot-0 (vgprBf16Temp/vgprAddrScratch) still held by the
              # deferred store. Unconditional (before the OOB guard, which may skip the scalar).
              if getattr(self, "_pendingPhase2b", None) is not None:
                storeCodeModule.add(self._commitPendingPhase2b())
              blockIdxM = tt0
              blockIdxN = element[0]
              if self._weaveMode and not self._weaveReadBeforeEpilogue:
                self._weaveEmitAll(storeCodeModule)
                storeCodeModule.add(self._popSubtileAccVgprReads(elementIdx))
              orphanSkipLabel = self._emitSubtileOobGuard(storeCodeModule, blockIdxM, blockIdxN,
                                                          labelPrefix="subtile_skip_orphan")
              sumIdx0 = self.ss.elementSumIdx[elementIdx]
              prefixOffset = self.parentWriter.states.c.startVgprValu
              tmpStoreCode = self._emit16bitSubtileScalarStore(addrCalc, sumIdx0, prefixOffset, tt0, blockIdxM=blockIdxM, blockIdxN=blockIdxN, forceSlc=fusedA2APushPass)
              storeCodeModule.add(tmpStoreCode)
              if orphanSkipLabel is not None:
                storeCodeModule.add(orphanSkipLabel)
              self.storesIssued += 1
          else:
            # sba=0 element (even tt0): defer SRD row increment until after N-group label.
            if self.ss.optSrdIncForRow and addrCalc.rowInc and not self._subtileDeferRow(addrCalc):
              self._subtilePendingSrdDInc = addrCalc.incrementToNextRow(self.kernel, "D", self.ss, self.tmpS01)
            partnerElementIdx = elementIdx + 1
            partnerExists = (partnerElementIdx < len(self.batchElements) and
                             self.batchElements[partnerElementIdx][1] == tt0 + 1)
            if not partnerExists:
              # Orphan element (no sba=1 partner in this batch): scalar 16bit store now.
              # Guard against OOB wave groups (same as paired store path).
              # Staggered store: drain any pending deferred buffer_store first (scalar store
              # reuses slot-0 regs the deferred store still holds). Unconditional.
              if getattr(self, "_pendingPhase2b", None) is not None:
                storeCodeModule.add(self._commitPendingPhase2b())
              blockIdxM = tt0
              blockIdxN = element[0]
              if self._weaveMode and not self._weaveReadBeforeEpilogue:
                self._weaveEmitAll(storeCodeModule)
                storeCodeModule.add(self._popSubtileAccVgprReads(elementIdx))
              # Early exit: skip this orphan scalar store if the wave group is outside the valid M/N tile bounds.
              orphanSkipLabel = self._emitSubtileOobGuard(storeCodeModule, blockIdxM, blockIdxN,
                                                          labelPrefix="subtile_skip_orphan")
              sumIdx0 = self.ss.elementSumIdx[elementIdx]
              prefixOffset = self.parentWriter.states.c.startVgprValu
              tmpStoreCode = self._emit16bitSubtileScalarStore(addrCalc, sumIdx0, prefixOffset, tt0, blockIdxM=blockIdxM, blockIdxN=blockIdxN, forceSlc=fusedA2APushPass)
              storeCodeModule.add(tmpStoreCode)
              if orphanSkipLabel is not None:
                storeCodeModule.add(orphanSkipLabel)
              self.storesIssued += 1
        elif tdmStore:
          tdmStagedElements.append((sumIdx, addrCalc.coordOffset0, addrCalc.coordOffset1))
        elif self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":#GSUGSU
          # elt0/batch0 still forceinitrow0 when rowInc==0.
          tmpStoreCode = self._addStoreSlot('TD', addrCalc, sumIdx, elementIdx, self.batchIdx,
                                            overrideAfterPrimerRows=_emitOverrideRows, comment="store TD not StoreRemapVectorWidth")
          storeCodeModule.add(tmpStoreCode)
          self.storesIssued += 1
        else:
          # Regular store path. If UseSubtileImpl NonEdge, guard against OOB wave groups.
          skipLabel = None
          if isSubtileNonEdge:
            tt0 = element[1]
            blockIdxM = tt0  # each tt0 maps to one mBlockSize-row block
            blockIdxN = element[0]
            # Early exit: skip this store if the wave group is outside the valid M/N tile bounds.
            skipLabel = self._emitSubtileOobGuard(storeCodeModule, blockIdxM, blockIdxN,
                                                  labelPrefix="subtile_skip_store")
          # Apply exec mask for partial M/N blocks (regular fp32 store path). Elided in
          # the full-tile fused store, where the mask is all-ones for every block.
          useAlign8 = (self.parentWriter.states.storeAlign8 and isSubtileNonEdge
                       and not self._fusedFullTileNoGuards())
          if useAlign8:
            tmpInrSgpr = self._epilogScratchSgpr(2*self.laneSGPRC)
            # wave32: 2 LGs x 8 rows/LG -> shift=1; wave64: 4 LGs x 4 rows/LG -> shift=2
            rowScaleShift = 1 if self.wavelen == 32 else 2
            # '*' not '**'; wave64 would pick the wrong slot.
            self._emitAlign8ExecMask(storeCodeModule, tmpInrSgpr, tmpInrSgpr+1*self.laneSGPRC, blockIdxM, blockIdxN,
                                     mGuardOffset=1, rowScaleShift=rowScaleShift)
            storeCodeModule.add(self.getEdgeMovInstType()(EXEC(), sgpr(tmpInrSgpr, self.laneSGPRC), "apply exec mask"))
            self._epilogScratchFree(tmpInrSgpr)
          # _emitOverrideRows reused from the top of this store loop (see _lookaheadRowInc).
          # An EDGE batch under fused A2A takes this path (is16bitSubtile requires not
          # self.edge), so it needs the same sc1 as the subtile path above.
          tmpStoreCode = self._addStoreSlot('D', addrCalc, sumIdx, elementIdx, self.batchIdx,
                                            overrideAfterPrimerRows=_emitOverrideRows, comment="store D",
                                            forceSlc=fusedA2APushPass)
          storeCodeModule.add(tmpStoreCode)
          direct = self.parentWriter.states.fusedA2ADirect
          if direct is not None:
            assert addrCalc.coordOffset1 == direct.rowSum + addrCalc.rowInc
            assert not self.ss.optSingleColVgpr or \
              addrCalc.globalOffset == addrCalc.coordOffset0 * self.parentWriter.states.bpeCexternal
            direct.rowSum = addrCalc.coordOffset1
            self._fusedA2ADirectRecs.append((addrCalc, sumIdx, elementIdx))
          if useAlign8:
            storeCodeModule.add(self.getEdgeMovInstType()(EXEC(), -1, "restore exec"))
          if skipLabel is not None:
            storeCodeModule.add(skipLabel)
          self.storesIssued += 1

        if (self.kernel["ProblemType"]["UseE"] and not self.kernel["ProblemType"]["Gradient"]) and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
          self.storesIssued += 1
        if self.storeBiasD == 1:
          self.storesIssued += 1

      else:
        if not self.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":#GSUGSU
          rpe = self.parentWriter.states.bpeCinternal // self.parentWriter.states.bpr
          module.add(self.parentWriter.storeRemapAddLocalWrite(self.kernel, self.ss, addrCalc, sumIdx*rpe))
          # Column Block Shape has been written to LDS
          # Now read back and write out to global memory
        else:
          tmpStoreCode = self._addStoreSlot('TD', addrCalc, sumIdx, comment="store TD StoreRemapVectorWidth")

          if self.kernel["GroupLoadStore"]:
            storeCode.add(tmpStoreCode)

          module.add(tmpStoreCode)

          self.storesIssued += 1
          if (self.kernel["ProblemType"]["UseE"] and not self.kernel["ProblemType"]["Gradient"]) and ((self.kernel["GlobalSplitU"] == 1 or self.kernel["GlobalSplitU"] == -1) or isPersistent(self.kernel)):
            self.storesIssued += 1
          if self.storeBiasD == 1:
            self.storesIssued += 1

      if wovenThis:
        module = wovenOuter
        if len(wovenTails) == wovenStores or elementIdx == len(self.batchElements) - 1:
          packTmpS01 = self._epilogScratchSgpr(self.laneSGPRC)
          bf16Struct, bf16Temps = self._bf16BorrowTemps()
          if bf16Temps is not None:
            module.add(self.packdata.interleaved(self.gwvw, wovenDest, wovenSrc, bf16Struct, packTmpS01, self.laneSGPRC,
                                                 inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu))
            for tail in wovenTails:
              module.add(tail)
          else:
            # the temporaries went since the group opened: every element converted right before its store
            for dest, src, tail in zip(wovenDest, wovenSrc, wovenTails):
              module.add(self.packdata(self.gwvw, dest, src, bf16CVTVgprStruct=bf16Struct, tmpS01=packTmpS01, laneSGPRC=self.laneSGPRC,
                                       inputPrefix="ValuC+", prefixOffset=self.parentWriter.states.c.startVgprValu))
              module.add(tail)
          self._bf16ReturnTemps(bf16Temps)
          self._epilogScratchFree(packTmpS01)
          wovenDest, wovenSrc, wovenTails = [], [], []
    assert not wovenTails, "bf16 store weave: a group was left without its conversion"

    # Deferred stores run after all the beta math and its load waits.
    deferStores = self.kernel["GroupLoadStore"] or groupSubtileStores
    self._finalizeSubtileOobGuards(
      storeCode if deferStores else module, interleaveStoreVmcnt and not deferStores)
    if self.kernel["ProblemType"]["StochasticRounding"]:
      self.parentWriter.vgprPool.checkIn(vgprRND)

    # Lever 1 (SubtileBf16EpilogueOpt Stage2): interior fast-path peel.
    #
    # `storeCode` (built above) is the GUARDED boundary body: per-element M/N OOB branches
    # plus per-block exec masks.  When the whole wave-group is provably in-bounds (every M
    # and N block interior) all of that overhead is dead weight.  Emit a runtime test that
    # branches to a parallel guard-free/mask-free interior body in that case, falling
    # through to the guarded body otherwise.
    #
    # Only peel when guards are actually present (partial problem) and the increments are
    # legacy self-contained (CompactLoopStore=False); a tile-aligned problem has no guards
    # so the baseline body is already the fast path.
    mGuardSgpr = self.parentWriter.states.subtileM32ValidBlocksSgpr
    nGuardSgpr = self.parentWriter.states.subtileN16ValidBlocksSgpr
    # `validM_wave` (clamped row count 0..waveGroupM) is kept alive in this SGPR by
    # `_emitSubtileGuards` for the exec-mask; use it for a ROW-accurate M interior test
    # (block-count SubtileMGuard=ceil(rows/16) can't distinguish a partial last block).
    validMWaveSgpr = self.parentWriter.states.subtileTotalMOffsetSgpr
    # Never peel inside the PLSIN fused NLL store, for two independent reasons:
    #   * that arm is only reachable through a front guard proving a full tile, so
    #     every block is already interior and the peel's runtime test is dead weight;
    #   * weave mode DRAINS codeAccVgprRead destructively (popFirstItem at each store
    #     site), so a second, runtime-selected copy of the store body would either
    #     double-drain the queue or emit an interior body with no accvgpr reads at all.
    # The guard SGPRs are normally None here (the fused arm skips them), which would
    # already fall out of the test below -- but the guarded path re-emits
    # them for A/B, so gate on the arm itself rather than relying on that side effect.
    inFusedNllStore = self.parentWriter.states.subtileFusedFullTileStore
    peelInterior = (is16bitSubtileMxf4
                    and not self.kernel["CompactLoopStore"]
                    and not inFusedNllStore
                    and (mGuardSgpr is not None or nGuardSgpr is not None)
                    and (mGuardSgpr is None or validMWaveSgpr is not None)
                    and len(self.batchElements) > 0)
    if needStoreWaitAlu:
      # One wait ahead of the grouped stores replaces the per-element wait after each pack.
      module.add(SWaitAlu(va_vdst=0, comment="wait for writes to complete"))
    if peelInterior:
      maxTt0 = max(e[1] for e in self.batchElements)
      maxBlockIdxN = max(e[0] for e in self.batchElements)
      interiorCode = self._buildSubtileInteriorStores(forceSlc=fusedA2APushPass)
      boundaryLabel = Label(self.parentWriter.labels.getNameInc("subtile_peel_boundary"),
                            "not fully interior -> guarded boundary store body")
      peelEndLabel = Label(self.parentWriter.labels.getNameInc("subtile_peel_end"),
                           "end of subtile store peel")
      peel = Module("subtileInteriorPeel")
      # Fully interior iff EVERY row/column this batch touches is in-bounds (monotone -> the
      # largest block covering it is fully valid).  Row/col-accurate (`>= extent`, i.e.
      # `> extent-1`) so a partial last block never takes the mask-free interior body.
      if mGuardSgpr is not None:
        mExtent = (maxTt0 + 1) * self.kernel["MatrixInstM"]  # M rows this batch stores through
        peel.add(_scmpGtU32(self.parentWriter, sgpr(validMWaveSgpr), mExtent - 1,
                            comment=f"fully interior in M? (validM_wave >= {mExtent})"))
        peel.add(SCBranchSCC0(labelName=boundaryLabel.getLabelName(),
                              comment="M not fully interior -> guarded boundary body"))
      if nGuardSgpr is not None:
        if self.parentWriter.states.storeAlign8:
          # SubtileNGuard = clamped valid-N COLUMN count; block covers 16 cols.
          nExtent = (maxBlockIdxN + 1) * 16
          nCmp = nExtent - 1
          nComment = f"fully interior in N? (NGuard >= {nExtent})"
        else:
          # SubtileNGuard = valid-N BLOCK count; block interior iff count > blockIdxN.
          nCmp = maxBlockIdxN
          nComment = f"fully interior in N? (NGuard > {maxBlockIdxN})"
        peel.add(_scmpGtU32(self.parentWriter, sgpr("SubtileNGuard"), nCmp,
                            comment=nComment))
        peel.add(SCBranchSCC0(labelName=boundaryLabel.getLabelName(),
                              comment="N not fully interior -> guarded boundary body"))
      peel.add(interiorCode)
      peel.add(SBranch(labelName=peelEndLabel.getLabelName(),
                       comment="interior stores done -> skip guarded boundary body"))
      peel.add(boundaryLabel)
      peel.add(storeCode)
      peel.add(peelEndLabel)
      module.add(peel)
    else:
      module.add(storeCode)

    if tdmStore:
      module.add(emitTDMStoreStaging(self, tdmStagedElements))
      if self.batchIdx == self.numBatches - 1 and getattr(self.ss, "_clsLoopLabel", None) is None:
        module.add(emitTDMStoreFlush(self))

    if self.parentWriter.db["CheckStoreC"]>=0:
      useBuffer = self.kernel["BufferStore"]
      # Note - CheckStoreC won't work for EDGE store cases since they load 0 for OOB, would need more sophisticated check
      # Note - TODO- CheckStoreC also won't work for StoreRemap
      module.add(SWaitCnt(vscnt=0, comment="CheckStoreC, wait for stores to complete"))
      for elementIdx in range(0, len(self.batchElements)):
        addr = self.ss.elementAddr[elementIdx].addrDVgpr
        sumIdx = self.ss.elementSumIdx[elementIdx]

        bps = self.kernel["ProblemType"]["DestDataType"].numBytes() * self.gwvw
        if self.kernel["BufferStore"]:
          addr0 = vgpr(addr)
          addr1 = sgpr("SrdC", 4)
        else:
          addr0 = vgpr(addr,2)
          addr1 = ""

        if self.kernel["ProblemType"]["DestDataType"].isHalf() or self.kernel["ProblemType"]["DestDataType"].isBFloat16():
          if not self.kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(self.parentWriter.chooseGlobalRead(useBuffer, bps, sumIdx//2, \
                                  addr0, addr1, soffset=0, offset=0, hi16=sumIdx%2))
          else:
            module.add(self.parentWriter.chooseGlobalRead(useBuffer, bps, sumIdx, \
                                  addr0, addr1, soffset=0, offset=0, hi16=0))
        elif self.kernel["ProblemType"]["DestDataType"].isInt32() or self.kernel["ProblemType"]["DestDataType"].isSingle():
          module.add(self.parentWriter.chooseGlobalRead(useBuffer, bps, sumIdx, \
                                addr0, addr1, soffset=0, offset=0))
        elif self.kernel["ProblemType"]["DestDataType"].isDouble() or self.kernel["ProblemType"]["DestDataType"].isSingleComplex() :
          module.add(self.parentWriter.chooseGlobalRead(useBuffer, bps, sumIdx*2, \
                                addr0, addr1, soffset=0, offset=0))
        elif self.kernel["ProblemType"]["DestDataType"].isDoubleComplex():
          module.add(self.parentWriter.chooseGlobalRead(useBuffer, bps, sumIdx*4, \
                                addr0, addr1, soffset=0, offset=0))
      module.add(SWaitCnt(vscnt=0, comment="CheckStoreC, wait for stores to complete"))
      # Add checks for expected values:
      module.add(SMovB32(sgpr(self.tmpS01), self.parentWriter.db["CheckStoreC"], "expected value"))
      for elementIdx in range(0, len(self.batchElements)):
        sumIdx = self.ss.elementSumIdx[elementIdx]
        # Need to fix for other types:
        assert (self.kernel["ProblemType"]["DestDataType"].isSingle() or self.kernel["ProblemType"]["DestDataType"].isInt32())
        module.add(self.parentWriter.getCmpAssert(self.parentWriter.asmAssert.eq, vgpr(sumIdx), sgpr(self.tmpS01)))


    if self.edge and (self.atomic or not self.kernel["BufferStore"]):
      # subsequent batch must start with full exec mask
      # BufferStore doesn't need exec since it used buffer range checking when
      # possible
      module.add(self.getEdgeMovInstType()(EXEC(), -1, "full mask -> exec"))

    if self.parentWriter.db["ConservativeWaitCnt"] & 0x40:
      module.add(SBarrier(comment="debug"))
      module.add(SWaitCnt(vscnt=0, comment="ConservativeWaitCnt"))
      module.add(SBarrier(comment="debug"))

  def _bf16StoreWeaveStores(self, is16bitSubtile, tdmStore) -> int:
    """Stores whose f32 -> bf16 conversion is emitted together, 0 for none.

    Without a conversion instruction (RDNA) an element is rounded by a chain of four dependent
    vector ALU instructions. PackData_BF16 interleaves the chains of the elements of one store;
    a store of one or two elements still leaves chains of one or two, bound by latency. Here the
    conversions of consecutive stores are emitted together, PackData_BF16.INTERLEAVE_WIDTH
    elements at a time, and the D stores of the group follow in their order: the same conversion
    instructions on the same values. A group opens only while the temporaries are free
    (_bf16TempsFree); if they are gone when its conversion is emitted (_bf16BorrowTemps), every
    element is converted right before its store instead. A store that precedes the conversion of its element (the E
    output) stays ahead of it, so the E stores of a group come before its D stores; each buffer
    keeps its own order. Only the plain store path: an element converted in place right before
    its own buffer store, on a target that counts stores apart from loads (globalStoreWait
    counts the stores issued in emission order otherwise)."""
    kernel = self.kernel
    if not (kernel["ProblemType"]["DestDataType"].isBFloat16() and self.needsAccumToDestConversion):
      return 0
    if not self._bf16InterleaveOn():
      return 0
    if self.gwvw not in (1, 2) or self.atomic or self.storeRemap or is16bitSubtile or tdmStore:
      return 0
    if kernel["GroupLoadStore"] or kernel["ExpertSchedulingMode"] > 0 or kernel.get("UseSubtileImpl"):
      return 0
    if kernel["_GlobalAccumulation"] in ("MultipleBuffer", "MultipleBufferSingleKernel"):
      return 0
    # an edge batch without buffer stores sets EXEC per element
    if self.edge and not kernel["BufferStore"]:
      return 0
    asmCaps = self.parentWriter.states.asmCaps
    if not (asmCaps["SeparateVscnt"] or asmCaps["SeparateVMcnt"]):
      return 0
    return PackData_BF16.INTERLEAVE_WIDTH // self.gwvw

  def _bf16InterleaveOn(self) -> bool:
    states = self.parentWriter.states
    return isinstance(self.packdata, PackData_BF16) and PackData_BF16.interleaveOn(self.kernel, states.archCaps, states.asmCaps)

  def _bf16TempsFree(self) -> bool:
    """Whether the pools have the registers of the interleaved conversion free, without growing:
    its temporaries together in the vgpr pool and a second lane mask in the sgpr pool."""
    numTemps = PackData_BF16.INTERLEAVE_WIDTH - 1
    return (self.parentWriter.vgprPool.availableBlock(numTemps, 1) >= numTemps
            and self.parentWriter.sgprPool.availableBlock(self.laneSGPRC, self.laneSGPRC) >= self.laneSGPRC)

  def _bf16BorrowTemps(self):
    """The registers of the interleaved conversion, for the conversion being emitted.

    Returns (cvtVgprStruct with vgprBf16TempExtra and sgprBf16Mask2 set, (first temporary, lane
    mask)), or (cvtVgprStruct, None) when the kernel does not convert interleaved or a pool does
    not have them free: the pools never grow for them, so the kernel declares the registers it
    declares without them, and a kernel that never finds them is the kernel without this path.
    The registers of the batch are checked out by now, so a free register holds nothing the
    conversion or the stores after it read. _bf16ReturnTemps gives them back once the conversion
    is emitted; they are never held across anything else."""
    struct = self.cvtVgprStruct
    if not self._bf16InterleaveOn() or not self._bf16TempsFree():
      return struct, None
    temps = self.parentWriter.vgprPool.checkOut(PackData_BF16.INTERLEAVE_WIDTH - 1, tag="bf16 interleaved conversion temporaries")
    mask = self.parentWriter.sgprPool.checkOutAligned(self.laneSGPRC, self.laneSGPRC, tag="bf16 interleaved conversion lane mask")
    return struct._replace(vgprBf16TempExtra=temps, sgprBf16Mask2=mask), (temps, mask)

  def _bf16ReturnTemps(self, borrowed):
    if borrowed is not None:
      self.parentWriter.vgprPool.checkIn(borrowed[0])
      self.parentWriter.sgprPool.checkIn(borrowed[1])

  def _pairedStoreClobbersBf16Consts(self):
    """True when the paired dwordx4 store overwrites the bf16 software-rounding
    constants before anything can read them, so emitting them is pure waste.

    The paired store aliases cvtVgprStruct.vgprBf16Temp..vgprBf16Inc as its 4-dword
    pack buffer (vPack+0..+3, see _emit16bitSubtilePairedStore) and packs with the
    native v_cvt_pk, which needs no mask/NaN/rounding-bias operand.  On the
    branch-free full-tile fused arm there is no beta C-convert, no E-convert and no
    edge/orphan fallback, so the three constants are written once per batch and never
    read.  Every other arm keeps them: the beta and loadE paths feed vgprBf16Mask to
    VCvtBF16toFP32, and the software pack path in PackData reads all three.
    """
    return (self._fusedFullTileNoGuards()
            and bool(self.kernel.get("UseSubtileImpl"))
            and not self.beta
            and not self.loadE)

  def _maskSubtileCLoad(self, loadCode, element):
    """Run a NonEdge subtile C load under the exec mask of its block.

    The per-block SrdC gating only skips blocks that are entirely out of range, and the C
    descriptor is unbounded, so a lane of a partial block would read past the end of C. The D
    store masks the same lanes. A fully out-of-range block may get a full or a partial mask
    here (an M-OOB block wraps to a full mask; an N-OOB block gets the partial-N mask, e.g.
    SubtileNGuard=5 at blockIdxN=1 enables columns 0-4). This is safe because the SrdC
    gating above already zeroes its num_records, and the load stays in the same module,
    right after that gating.

    The over-read is only validated by a hardware guard-page test on gfx950, so other
    architectures keep the unmasked load. The caller does not use this for GroupLoadStore,
    whose loads are emitted apart from the per-block SrdC gating that this mask relies on.
    """
    states = self.parentWriter.states
    if (self.edge or not _isGfx950(self.kernel) or not self.kernel.get("UseSubtileImpl")
        or not states.storeAlign8
        or self.kernel["_GlobalAccumulation"] in ("MultipleBufferSingleKernel", "MultipleBuffer")
        or states.subtileM32ValidBlocksSgpr is None or states.subtileN16ValidBlocksSgpr is None
        or self._fusedFullTileNoGuards()):
      return loadCode
    module = Module("maskedCLoad")
    tmpSgpr = self._epilogScratchSgpr(2*self.laneSGPRC)
    # wave32: 2 LGs x 8 rows/LG -> shift=1; wave64: 4 LGs x 4 rows/LG -> shift=2.
    rowScaleShift = 1 if self.wavelen == 32 else 2
    self._emitAlign8ExecMask(module, tmpSgpr, tmpSgpr + self.laneSGPRC, blockIdxM=element[1],
                             blockIdxN=element[0], mGuardOffset=1, rowScaleShift=rowScaleShift)
    module.add(self.getEdgeMovInstType()(EXEC(), sgpr(tmpSgpr, self.laneSGPRC), "mask C load lanes"))
    self._epilogScratchFree(tmpSgpr)
    module.add(loadCode)
    module.add(self.getEdgeMovInstType()(EXEC(), -1, "restore exec"))
    return module

  def _fusedFullTileNoGuards(self):
    """True inside the branch-free FULL-TILE fused NLL store: every per-store bounds
    check (OOB skip branches, paired-store both-blocks-valid test, align8 exec mask)
    is provably dead here and is not emitted. See
    KernelWriterAssembly._plsinFusedNoGuards for the full-tile argument.
    """
    return self.parentWriter._plsinFusedNoGuards()

  def _fusedA2ALoadFlagBaseAndRank(self, module, flagBaseSgpr, dstRankSgpr, nShardSgpr, tmpSgpr):
    """Scan for this WG's dst_rank, then load that peer's flag and recv bases.

    dst_rank is a per-WG constant: n_shard is a multiple of MacroTile0, so every
    macro-tile lies within one rank's shard.  The scan takes the highest j with
    j*n_shard <= n_col_base_wg = WorkGroup0*MT0; ranks j >= FusedW never qualify,
    so unrolling to FUSED_A2A_MAX_RANKS is harmless.

    The scan is pure SALU: no s_load is in flight while the candidates are being
    computed, so the single load that follows cannot hit an SMEM WAW.

    Args:
      module:       Module to append instructions to.
      flagBaseSgpr: 4-ALIGNED quad receiving peer_flagPtr[dst_rank] then
                    peer_bufPtr[dst_rank].
      dstRankSgpr:  1 SGPR to receive dst_rank (integer rank index).
      nShardSgpr:   persistent SGPR holding n_shard (element units).
      tmpSgpr:      2 scratch SGPRs; tmpSgpr+0 = n_col_base_wg, tmpSgpr+1 = candidate.
    """
    emitFusedA2ADstRankScan(module, self.parentWriter, dstRankSgpr, nShardSgpr, tmpSgpr)
    fusedA2ALoadFlagBaseByRank(module, self.parentWriter, flagBaseSgpr, dstRankSgpr, "FusedPeerGroupPtr")

  def _fusedA2AComputeCopyFields(self, module, packetElementLog2,
                                 pS, jS, myRankS, nS, nShardS,
                                 addressDS, srcPitchS, recvBaseS,
                                 outSrcBaseS, outSrcPitchS,
                                 outNShardPkS, outDstSliceS, outRectYS,
                                 tmpS, tokenRowS, tmp64S, bandRows):
    """Turn the all-to-all geometry into SdmaPacketEmitter's COPY_SUBWIN field
    inputs, per (peer p, token-tile j) with this card == myRank.  Below, MT1
    stands for bandRows and j for the band when a band spans several
    token-tiles.

    This lives here rather than in the emitter because it is the A2A layout,
    not the packet format: everything below names D, peer_bufPtr and
    the token-tiling.  In bf16 elements:

      src       = D + (j*MT1)*ldd + p*nShard              src_pitch = ldd
      dst       = peer_bufPtr[p] + (myRank*N + j*MT1)*nShard
                                                          dst_pitch = nShard
      rect_x    = nShard                 (feature, contiguous)
      rect_y    = min(MT1, N - j*MT1)    (clamped: the tail tile is partial)
      slice     = MT1 * nShard           (one band's plane; BOTH src and dst)

    One slice serves both sides: RECT_Z is 0, so it never enters addressing and
    only has to satisfy RECT_X * RECT_Y <= SLICE_PITCH, which MT1*nShard meets
    exactly.  The whole D plane would too, but M*N is unbounded in the problem
    size and the field is only 28 bits.

    The four packet COORDINATES are folded into the two 64-bit bases here,
    which is what leaves N unconstrained by the 14-bit coordinate fields.

    Unit conversion happens here, not in the emitter: every X-direction field
    leaves ALREADY IN PACKET ELEMENTS while outRectYS stays in ROWS, the
    hardware not scaling y.  outNShardPkS is both dst_pitch and rect_x, the
    same nShard.  Divisibility by the packet element is a
    precondition (the GemmA2AShape predicate); a non-multiple truncates here.

    The two shifts use different amounts: elements->bytes uses D_ELEMENT_LOG2,
    elements->packet-elements uses packetElementLog2 minus it.  Conflating them
    is a silent 8x address error.

    Both folds are 64-bit: neither product is bounded once the coordinates are
    folded in.

    recvBaseS is updated IN PLACE; addressDS is read-only.  All three scratch
    registers are dead on return: tmpS is reused between uses, tokenRowS must
    NOT be (j*MT1 stays live across the whole body), and tmp64S is a 2-ALIGNED
    pair.
    """
    mt1 = bandRows
    # The fused-A2A path is bf16-only; D_ELEMENT_LOG2 is sizeof(bf16) in bytes.
    D_ELEMENT_LOG2 = 1
    pkShift = packetElementLog2 - D_ELEMENT_LOG2

    module.add(SMulI32(dst=sgpr(tokenRowS), src0=sgpr(jS), src1=mt1,
                       comment="token row of tile j = j * MT1 (folded into the bases)"))

    # --- src fold: AddressD + (j*MT1*ldd + p*nShard) * sizeof(bf16) ---
    module.add(SMulI32(dst=sgpr(tmpS), src0=sgpr(pS), src1=sgpr(nShardS),
                       comment="src_x = p * nShard (folded into the base, not a field)"))
    module.add(SMulHIU32(dst=sgpr(tmp64S + 1), src0=sgpr(tokenRowS), src1=sgpr(srcPitchS),
                         comment="src row offset = j*MT1 * ldd (64-bit: unbounded in N and ldd) (hi)"))
    module.add(SMulI32(dst=sgpr(tmp64S + 0), src0=sgpr(tokenRowS), src1=sgpr(srcPitchS),
                       comment="src row offset = j*MT1 * ldd (64-bit: unbounded in N and ldd) (lo)"))
    module.add(SAddU32(dst=sgpr(tmp64S + 0), src0=sgpr(tmp64S + 0), src1=sgpr(tmpS),
                       comment="+ p*nShard (feature offset)"))
    module.add(SAddCU32(dst=sgpr(tmp64S + 1), src0=sgpr(tmp64S + 1), src1=0,
                        comment="propagate carry into the high word"))
    module.add(SLShiftLeftB64(dst=sgpr(tmp64S, 2), src=sgpr(tmp64S, 2),
                              shiftHex=D_ELEMENT_LOG2,
                              comment="src offset: elements -> bytes (sizeof(bf16))"))
    module.add(SAddU64(dst=sgpr(outSrcBaseS, 2), src0=sgpr(addressDS, 2),
                       src1=sgpr(tmp64S, 2),
                       comment="srcBase = D + src offset (src_x/src_y now 0)"))

    # --- dst fold: recvBase += (myRank*N + j*MT1) * nShard * sizeof(bf16) ---
    module.add(SMulI32(dst=sgpr(tmpS), src0=sgpr(myRankS), src1=sgpr(nS),
                       comment="myRank * N"))
    module.add(SAddU32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=sgpr(tokenRowS),
                       comment="dst row = myRank*N + j*MT1 (folded, not a field)"))
    module.add(SMulHIU32(dst=sgpr(tmp64S + 1), src0=sgpr(tmpS), src1=sgpr(nShardS),
                         comment="dst row offset = dst row * nShard (64-bit product) (hi)"))
    module.add(SMulI32(dst=sgpr(tmp64S + 0), src0=sgpr(tmpS), src1=sgpr(nShardS),
                       comment="dst row offset = dst row * nShard (64-bit product) (lo)"))
    module.add(SLShiftLeftB64(dst=sgpr(tmp64S, 2), src=sgpr(tmp64S, 2),
                              shiftHex=D_ELEMENT_LOG2,
                              comment="dst offset: elements -> bytes (sizeof(bf16))"))
    module.add(SAddU64(dst=sgpr(recvBaseS, 2), src0=sgpr(recvBaseS, 2),
                       src1=sgpr(tmp64S, 2),
                       comment="dstBase = recv slot + dst offset (dst_x/dst_y now 0)"))

    module.add(SMulI32(dst=sgpr(outDstSliceS), src0=sgpr(nShardS), src1=mt1,
                       comment="dst_slice = MT1 * nShard (one band's plane)"))
    module.add(SSubU32(dst=sgpr(outRectYS), src0=sgpr(nS), src1=sgpr(tokenRowS),
                       comment="N - j*MT1 (tokens left in this tile)"))
    module.add(SMinU32(dst=sgpr(outRectYS), src0=sgpr(outRectYS), src1=mt1,
                       comment="rect_y = min(MT1, N - j*MT1) (clamp tail tile)"))

    # --- X-direction fields -> packet elements (rect_y stays in rows). ---
    # ldd and nShard are persistent SGPRs, so these two land in scratch rather
    # than being scaled in place.
    module.add(SLShiftRightB32(dst=sgpr(outSrcPitchS), src=sgpr(srcPitchS), shiftHex=pkShift,
                               comment="src_pitch = ldd (bf16 elems -> packet elems)"))
    module.add(SLShiftRightB32(dst=sgpr(outNShardPkS), src=sgpr(nShardS), shiftHex=pkShift,
                               comment="nShard (bf16 elems -> packet elems; dst_pitch AND rect_x)"))
    module.add(SLShiftRightB32(dst=sgpr(outDstSliceS), src=sgpr(outDstSliceS), shiftHex=pkShift,
                               comment="slice, src AND dst (bf16 elems -> packet elems)"))

  def _fusedRSComputeCopyFields(self, module, packetElementLog2,
                                ownerS, bandS, myRankS, segNS,
                                addressDS, srcPitchS, recvBaseS,
                                outSrcBaseS, outSrcPitchS,
                                outMPkS, outSliceS, outRectYS,
                                tmpS, tokenRowS, tmp64S, bandRows):
    """FusedA2A=GemmRS counterpart of _fusedA2AComputeCopyFields: the COPY_SUBWIN fields that send
    band bandS (absolute, bandRows token rows) to its owner ownerS, at bf16 element
    peer_bufPtr[owner] + (myRank*segN + band*bandRows - owner*segN)*M of the owner's receive buffer.
    Outputs and scratch follow _fusedA2AComputeCopyFields; outMPkS is dst_pitch and rect_x.
    """
    D_ELEMENT_LOG2 = 1
    pkShift = packetElementLog2 - D_ELEMENT_LOG2
    mS = "SizesFree+0"

    module.add(SMulI32(dst=sgpr(tokenRowS), src0=sgpr(bandS), src1=bandRows,
                       comment="fused-RS COPY: token row = band * %u" % bandRows))
    module.add(SMulHIU32(dst=sgpr(tmp64S + 1), src0=sgpr(tokenRowS), src1=sgpr(srcPitchS),
                         comment="fused-RS COPY: src offset = token row * ldd (hi)"))
    module.add(SMulI32(dst=sgpr(tmp64S + 0), src0=sgpr(tokenRowS), src1=sgpr(srcPitchS),
                       comment="fused-RS COPY: src offset = token row * ldd (lo)"))
    module.add(SLShiftLeftB64(dst=sgpr(tmp64S, 2), src=sgpr(tmp64S, 2), shiftHex=D_ELEMENT_LOG2,
                              comment="fused-RS COPY: src offset in bytes"))
    module.add(SAddU64(dst=sgpr(outSrcBaseS, 2), src0=sgpr(addressDS, 2), src1=sgpr(tmp64S, 2),
                       comment="fused-RS COPY: srcBase = D + src offset"))

    module.add(SSubU32(dst=sgpr(tmpS), src0=sgpr(myRankS), src1=sgpr(ownerS),
                       comment="fused-RS COPY: myRank - owner"))
    module.add(SMulI32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=sgpr(segNS),
                       comment="fused-RS COPY: (myRank - owner) * segN"))
    module.add(SAddU32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=sgpr(tokenRowS),
                       comment="fused-RS COPY: dst row = myRank*segN + token row - owner*segN"))
    module.add(SMulHIU32(dst=sgpr(tmp64S + 1), src0=sgpr(tmpS), src1=sgpr(mS),
                         comment="fused-RS COPY: dst offset = dst row * M (hi)"))
    module.add(SMulI32(dst=sgpr(tmp64S + 0), src0=sgpr(tmpS), src1=sgpr(mS),
                       comment="fused-RS COPY: dst offset = dst row * M (lo)"))
    module.add(SLShiftLeftB64(dst=sgpr(tmp64S, 2), src=sgpr(tmp64S, 2), shiftHex=D_ELEMENT_LOG2,
                              comment="fused-RS COPY: dst offset in bytes"))
    module.add(SAddU64(dst=sgpr(recvBaseS, 2), src0=sgpr(recvBaseS, 2), src1=sgpr(tmp64S, 2),
                       comment="fused-RS COPY: dstBase = recv buffer + dst offset"))

    module.add(SMulI32(dst=sgpr(outSliceS), src0=sgpr(mS), src1=bandRows,
                       comment="fused-RS COPY: slice = M * %u" % bandRows))
    module.add(SMovB32(dst=sgpr(outRectYS), src=bandRows, comment="fused-RS COPY: rect_y = %u" % bandRows))
    module.add(SLShiftRightB32(dst=sgpr(outSrcPitchS), src=sgpr(srcPitchS), shiftHex=pkShift,
                               comment="fused-RS COPY: src_pitch = ldd in packet elements"))
    module.add(SLShiftRightB32(dst=sgpr(outMPkS), src=sgpr(mS), shiftHex=pkShift,
                               comment="fused-RS COPY: dst_pitch = rect_x = M in packet elements"))
    module.add(SLShiftRightB32(dst=sgpr(outSliceS), src=sgpr(outSliceS), shiftHex=pkShift,
                               comment="fused-RS COPY: slice in packet elements"))

  def _fusedA2AComputeFlagAddr(self, module, flagBaseS, myRankS, outAddrS, tmpS,
                               atomic="the ATOMIC is an ADD_RTN_32"):
    """Compute the ATOMIC target peer_flagPtr[p] + myRank*4 into outAddrS (2
    SGPRs), a 64-bit add.  flagBaseS is peer_flagPtr[p]; tmpS is one scratch SGPR.

    The flag is indexed by SOURCE rank only: source j raises it once per launch,
    matching the "== 1" drain predicate.
    """
    module.add(SLShiftLeftB32(dst=sgpr(tmpS), src=sgpr(myRankS), shiftHex=2,
                              comment="myRank * 4 (u32 flag-slot byte offset: %s)" % atomic))
    module.add(SAddU32(dst=sgpr(outAddrS + 0), src0=sgpr(flagBaseS + 0), src1=sgpr(tmpS),
                       comment="flag addr lo = peer_flagPtr[p] + myRank*4"))
    module.add(SAddCU32(dst=sgpr(outAddrS + 1), src0=sgpr(flagBaseS + 1), src1=0,
                        comment="flag addr hi (carry)"))

  def _emitFusedA2ASdmaIssue(self, module, dstRankSgpr, myRankSgpr, nShardSgpr,
                             flagBaseSgpr, tmpSgpr, bandSgpr, bandRows):
    """Build and submit this (peer, band)'s SDMA COPY, from the single elected
    lane of the elected WG.

    The SDMA engine reads the completed band from HBM, which is why every A2A
    store carries sc1.

      COPY_LINEAR_SUBWIN  D[j*MT1 .. , dst_rank*nShard ..]  ->  peer's recv slot

    No signal follows it here: _emitFusedA2AQueueTailAtomics closes the queue
    once its last COPY is submitted. One queue per peer, selected by dst_rank
    out of the flattened per-queue pointer groups in the kernarg segment.

    src_pitch is the real StrideD1J (== ldd), so a padded ldd is handled.  This
    packet DOES still assume D is COLUMN MAJOR (feature contiguous, dMStride ==
    1): the feature offset is added as a plain element count while the token
    offset is scaled by the pitch, so a row-major D would need the two swapped,
    not merely a different pitch.

    The four packet coordinates are FOLDED into the 64-bit base addresses by
    _fusedA2AComputeCopyFields and emitted as literal 0, leaving N unconstrained.
    What still has to fit -- rect_x, rect_y, src_pitch -- is packed unmasked, so
    an over-range value corrupts a neighbouring field. The GemmA2AShape predicate
    bounds rect_x and src_pitch; the MacroTile1 limit in Solution.py bounds rect_y.

    FusedA2A=GemmRS takes its fields from _fusedRSComputeCopyFields instead.

    Args:
      dstRankSgpr:  1 SGPR, the peer rank p (== this WG's dst_rank).
      myRankSgpr:   1 SGPR, this card's rank.
      nShardSgpr:   persistent SGPR, n_shard (also dst_pitch and rect_x); GemmRS: segN.
      flagBaseSgpr: 4 SGPRs, peer_flagPtr[dst_rank] then peer_bufPtr[dst_rank];
                    peer_bufPtr is folded in place, peer_flagPtr is left intact.
      tmpSgpr:      2 scratch SGPRs.
      bandSgpr:     1 SGPR, or the name of one, the band index (WorkGroup1 at one
                    token-tile per band).
      bandRows:     token rows per band, MT1 * token-tiles per band.
    """

    kw        = self.parentWriter
    layout    = fusedA2AKernArgLayout()
    fusedBase = kw.states.fusedA2AKernArgBase
    gfx1250   = kw.states.version[:2] == (12, 5)
    pkt       = SdmaPacketEmitter(gfx1250=gfx1250)
    ring      = SdmaRingEmitter(groupImm=fusedBase + layout["peer_0_flagPtr"], gfx1250=gfx1250)
    bandAtomic = self.kernel["ProblemType"]["FusedA2A"] == "GemmRS"
    reserveDwords = COPY_PACKET_DWORDS + (ATOMIC_PACKET_DWORDS if bandAtomic else 0)

    module.addComment1("fused-A2A: build + submit the SDMA COPY_SUBWIN packet")

    # --- this queue's cursor pair sits at the front of the counter block, so
    #     the base is FusedCounterPtr and only the per-queue stride is
    #     computed; the emitter takes it as the SMEM SOFFSET. ---
    cursorOffSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_sdmaCursorOff", preventOverflow=False)
    module.add(SLShiftLeftB32(dst=sgpr(cursorOffSgpr), src=sgpr(dstRankSgpr),
                              shiftHex=int(log2(CURSOR_PAIR_BYTES)),
                              comment="cursor pair byte offset = dst_rank * %d" % CURSOR_PAIR_BYTES))

    # --- the counter buffer was zeroed for this launch; seed the private
    #     room-check cache from the live hardware rptr. ---
    cachedIdxSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_sdmaCachedIdx", preventOverflow=False)
    ring.emitSeedCursorsAndCache(module, kw, "FusedPeerGroupPtr", "FusedCounterPtr",
                                 cursorOffSgpr, cachedIdxSgpr)

    # --- destination base: peer_bufPtr[dst_rank], the upper pair of the quad the
    #     caller loaded.  Folded in place; the caller reloads the quad per issue. ---
    recvBaseSgpr = flagBaseSgpr + 2

    # --- field arithmetic (element units).  j == WorkGroup1 (the token-tile),
    #     M == SizesFree+0 (feature extent; only feeds the don't-care src_slice),
    #     N == SizesFree+1 (token). ---
    # src_pitch is D's stride along the TOKEN axis (index 1): src_y = j*MT1 is the
    # token coordinate, so the engine advances src_pitch elements per token.  That is
    # StrideD1J (== ldd), NOT the M extent.  strideRef('D', 1) never const-folds
    # (KernelWriterAssembly.strideRef only const-folds dim 0), and StridesD is a
    # persistent sgpr (KernelWriter.py defineSgpr("StridesD")) that the post-loop
    # release tagList never frees -- so no kernarg load is needed here.
    packedC1     = self.kernel["PackedC1IndicesX"]
    srcPitchName = "StrideD%s" % kw.states.indexChars[packedC1[0]]
    # Scratch and packet-element forms for the callee; see its docstring for what
    # each one carries and why tokenRowS cannot share tmpSgpr.
    fldSgpr = kw.sgprPool.checkOut(5, tag="fusedA2A_sdmaFields", preventOverflow=False)
    (tokenRowS, sliceS, rectYS,
     srcPitchPkS, nShardPkS) = (fldSgpr + i for i in range(5))
    # Both must be 2-ALIGNED: they feed s_lshl_b64 / the 64-bit add, which need
    # SReg_64 operands.  tmpSgpr is a plain checkOut(2) and is NOT usable there.
    # srcBaseSgpr holds the folded copy of AddressD, which is persistent and must
    # not be clobbered.
    srcBaseSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_sdmaSrcBase", preventOverflow=False)
    tmp64Sgpr   = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_sdmaOffset64", preventOverflow=False)
    if self.kernel["ProblemType"]["FusedA2A"] == "GemmRS":
      self._fusedRSComputeCopyFields(module, pkt.packetElementLog2,
                                     dstRankSgpr, bandSgpr, myRankSgpr, nShardSgpr,
                                     kw.sgprs["AddressD"], srcPitchName, recvBaseSgpr,
                                     srcBaseSgpr, srcPitchPkS,
                                     nShardPkS, sliceS, rectYS,
                                     tmpSgpr, tokenRowS, tmp64Sgpr, bandRows)
    else:
      self._fusedA2AComputeCopyFields(module, pkt.packetElementLog2,
                                      dstRankSgpr, bandSgpr, myRankSgpr,
                                      "SizesFree+1", nShardSgpr,
                                      kw.sgprs["AddressD"], srcPitchName, recvBaseSgpr,
                                      srcBaseSgpr, srcPitchPkS,
                                      nShardPkS, sliceS, rectYS,
                                      tmpSgpr, tokenRowS, tmp64Sgpr, bandRows)
    kw.sgprPool.checkIn(tmp64Sgpr)  # dead once the two bases are folded

    # --- packet dwords: SGPRs because the ring stores are scalar. ---
    # 4-ALIGNED, which is stricter than the 2-alignment the VGPR layout needed.
    # SMEM requires SDATA to be a multiple of four for stores wider than two
    # Dwords, so a 4-aligned start is what lets 13 dwords go out as x4/x4/x4/x1
    # instead of degrading into narrower pieces.
    #
    # gfx1250: the same block in VGPRs, see emitPlacePacket.
    if gfx1250:
      pktBlock = kw.vgprPool.checkOutAligned(COPY_PACKET_DWORDS, 4, tag="fusedA2A_sdmaPacket")
      self._emitFusedA2ABuildCopyV(module, pkt, pktBlock, srcBaseSgpr, recvBaseSgpr,
                                   srcPitchPkS, sliceS, nShardPkS, rectYS)
    else:
      pktBlock = kw.sgprPool.checkOutAligned(COPY_PACKET_DWORDS, 4,
                                             tag="fusedA2A_sdmaPacket", preventOverflow=False)
      # sliceS deliberately feeds both slice fields; see _fusedA2AComputeCopyFields.
      pkt.emitBuildCopyPacket(module, pktBlock,
                              srcBaseSgpr, srcPitchPkS, sliceS,
                              recvBaseSgpr, nShardPkS, sliceS,
                              nShardPkS, rectYS)
    kw.sgprPool.checkIn(fldSgpr)
    kw.sgprPool.checkIn(srcBaseSgpr)

    curSgpr  = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_sdmaCur", preventOverflow=False)
    pendSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_sdmaPend", preventOverflow=False)
    offSgpr  = kw.sgprPool.checkOut(1, tag="fusedA2A_sdmaOff", preventOverflow=False)
    ring.emitReserveQueueSpace(module, kw, "FusedPeerGroupPtr", "FusedCounterPtr", cursorOffSgpr,
                               cachedIdxSgpr, reserveDwords * 4, curSgpr, offSgpr)
    module.add(SMovB64(dst=sgpr(pendSgpr, 2), src=sgpr(curSgpr, 2),
                       comment="pending = reserved base"))
    ring.emitPlacePacket(module, kw, "FusedPeerGroupPtr", pktBlock, COPY_PACKET_DWORDS,
                         pendSgpr, offSgpr)
    if bandAtomic:
      self._emitFusedRSBandAtomic(module, pkt, ring, pktBlock, dstRankSgpr, myRankSgpr, flagBaseSgpr, tmpSgpr,
                                  bandSgpr, pendSgpr)
    ring.emitSubmitPacket(module, kw, "FusedPeerGroupPtr", "FusedCounterPtr", cursorOffSgpr,
                          curSgpr, pendSgpr)

    (kw.vgprPool if gfx1250 else kw.sgprPool).checkIn(pktBlock)
    kw.sgprPool.checkIn(offSgpr)
    kw.sgprPool.checkIn(pendSgpr)
    kw.sgprPool.checkIn(curSgpr)
    kw.sgprPool.checkIn(cachedIdxSgpr)
    kw.sgprPool.checkIn(cursorOffSgpr)

  def _emitFusedA2AQueueTailAtomics(self, module, dstRankSgpr, myRankSgpr,
                                    flagBaseSgpr, tmpSgpr, peerFlag=True):
    """Close this card's queue to dst_rank with two ATOMIC ADD_RTN_32 in one
    reservation, behind every COPY already on it:
      peer_flagPtr[dst_rank][my_rank]               += 1   (dst_rank's DRAIN_RECV)
      peer_flagPtr[my_rank] + FUSED_A2A_OUTBOUND_OFFSET += 1   (this card's DRAIN_SEND)
    Once every queue has carried them, and on gfx1250 the CU atomics have stood in
    for each missing queue, each flag slot reads 1 and the outbound counter reads W.
    Without peerFlag, only the outbound ATOMIC.

    MUST be emitted after the last _emitFusedA2ASdmaIssue submit on this queue.

    Args:
      dstRankSgpr:  1 SGPR, the peer rank whose queue carries the signals.
      myRankSgpr:   1 SGPR, this card's rank.
      flagBaseSgpr: 2 SGPRs, peer_flagPtr[dst_rank].
      tmpSgpr:      1 scratch SGPR.
    """

    kw        = self.parentWriter
    layout    = fusedA2AKernArgLayout()
    fusedBase = kw.states.fusedA2AKernArgBase
    gfx1250   = kw.states.version[:2] == (12, 5)
    pkt       = SdmaPacketEmitter(gfx1250=gfx1250)
    ring      = SdmaRingEmitter(groupImm=fusedBase + layout["peer_0_flagPtr"], gfx1250=gfx1250)

    module.addComment1("fused-A2A: build + submit the SDMA queue-tail ATOMICs (%s)"
                       % ("peer flag, outbound" if peerFlag else "outbound"))

    # A SCRATCH group offset: the loader overwrites it, and the ring emitters
    # below need FusedPeerGroupPtr left pointing at dst_rank's queue.
    selfBaseSgpr = kw.sgprPool.checkOutAligned(4, 4, tag="fusedA2A_obSelfBase", preventOverflow=False)
    grpTmpSgpr   = kw.sgprPool.checkOut(1, tag="fusedA2A_obGroup", preventOverflow=False)
    fusedA2ALoadFlagBaseByRank(module, self.parentWriter, selfBaseSgpr, myRankSgpr, grpTmpSgpr)
    kw.sgprPool.checkIn(grpTmpSgpr)

    module.add(SAddU32(dst=sgpr(selfBaseSgpr + 0), src0=sgpr(selfBaseSgpr + 0),
                       src1=FUSED_A2A_OUTBOUND_OFFSET,
                       comment="outbound counter lo = peer_flagPtr[my_rank] + %d"
                               % FUSED_A2A_OUTBOUND_OFFSET))
    module.add(SAddCU32(dst=sgpr(selfBaseSgpr + 1), src0=sgpr(selfBaseSgpr + 1), src1=0,
                        comment="outbound counter hi (carry)"))

    cursorOffSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_obCursorOff", preventOverflow=False)
    module.add(SLShiftLeftB32(dst=sgpr(cursorOffSgpr), src=sgpr(dstRankSgpr),
                              shiftHex=int(log2(CURSOR_PAIR_BYTES)),
                              comment="cursor pair byte offset = dst_rank * %d" % CURSOR_PAIR_BYTES))

    cachedIdxSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_obCachedIdx", preventOverflow=False)
    ring.emitRefreshCache(module, kw, "FusedPeerGroupPtr", cachedIdxSgpr)

    if gfx1250:
      pktBlock = kw.vgprPool.checkOutAligned(ATOMIC_PACKET_DWORDS, 4, tag="fusedA2A_obPacket")
    else:
      pktBlock = kw.sgprPool.checkOutAligned(ATOMIC_PACKET_DWORDS, 4,
                                             tag="fusedA2A_obPacket", preventOverflow=False)
    if peerFlag:
      flagAddrSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_obFlagAddr", preventOverflow=False)
      self._fusedA2AComputeFlagAddr(module, flagBaseSgpr, myRankSgpr, flagAddrSgpr, tmpSgpr)
      self._emitFusedA2ABuildAtomic(module, pkt, pktBlock, flagAddrSgpr)
      kw.sgprPool.checkIn(flagAddrSgpr)
    else:
      self._emitFusedA2ABuildAtomic(module, pkt, pktBlock, selfBaseSgpr)

    curSgpr  = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_obCur", preventOverflow=False)
    pendSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_obPend", preventOverflow=False)
    offSgpr  = kw.sgprPool.checkOut(1, tag="fusedA2A_obOff", preventOverflow=False)
    ring.emitReserveQueueSpace(module, kw, "FusedPeerGroupPtr", "FusedCounterPtr", cursorOffSgpr,
                               cachedIdxSgpr, (2 if peerFlag else 1) * ATOMIC_PACKET_DWORDS * 4, curSgpr, offSgpr)
    module.add(SMovB64(dst=sgpr(pendSgpr, 2), src=sgpr(curSgpr, 2),
                       comment="pending = reserved base"))
    ring.emitPlacePacket(module, kw, "FusedPeerGroupPtr", pktBlock, ATOMIC_PACKET_DWORDS,
                         pendSgpr, offSgpr)

    # Second packet into the same block, below the placement above
    # (emitPlacePacket, BLOCK REUSE); the wrap padding went out with it.
    #
    # gfx1250: the block of lane 1, built and placed inside one narrow-EXEC span.
    if peerFlag:
      if gfx1250:
        module.add(self.getEdgeMovInstType()(EXEC(), 2, "fused-A2A: the outbound ATOMIC lane"))
      else:
        module.add(SMovB32(dst=sgpr(offSgpr), src=0, comment="outbound ATOMIC follows the flag ATOMIC: no further padding"))
      self._emitFusedA2ABuildAtomic(module, pkt, pktBlock, selfBaseSgpr)
      ring.emitPlacePacket(module, kw, "FusedPeerGroupPtr", pktBlock, ATOMIC_PACKET_DWORDS,
                           pendSgpr, None if gfx1250 else offSgpr)
      if gfx1250:
        module.add(self.getEdgeMovInstType()(EXEC(), -1, "fused-A2A: end of the outbound ATOMIC lane"))
        module.add(self.getEdgeMovInstType()(EXEC(), 1, "fused-A2A: back to lane 0"))
    ring.emitSubmitPacket(module, kw, "FusedPeerGroupPtr", "FusedCounterPtr", cursorOffSgpr,
                          curSgpr, pendSgpr)

    kw.sgprPool.checkIn(offSgpr)
    kw.sgprPool.checkIn(pendSgpr)
    kw.sgprPool.checkIn(curSgpr)
    (kw.vgprPool if gfx1250 else kw.sgprPool).checkIn(pktBlock)
    kw.sgprPool.checkIn(cachedIdxSgpr)
    kw.sgprPool.checkIn(cursorOffSgpr)
    kw.sgprPool.checkIn(selfBaseSgpr)

  def _emitFusedRSBandAtomic(self, module, pkt, ring, pktBlock, ownerSgpr, myRankSgpr, flagBaseSgpr, tmpSgpr,
                             bandSgpr, pendSgpr):
    """Place, behind the band's COPY in its reservation, the ATOMIC adding the band's bit
    (fusedRSBandBit) to peer_flagPtr[owner][myRank]. Lane 1 builds and places it (emitPlacePacket, BLOCK REUSE).
    tmpSgpr: 2 scratch SGPRs."""
    kw = self.parentWriter
    assert pkt.gfx1250, "FusedA2A=GemmRS places packets from VGPR lanes"
    flagAddrSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedRS_bandFlagAddr", preventOverflow=False)
    self._fusedA2AComputeFlagAddr(module, flagBaseSgpr, myRankSgpr, flagAddrSgpr, tmpSgpr)
    fusedRSBandBit(module, tmpSgpr + 1, bandSgpr, ownerSgpr)
    module.add(self.getEdgeMovInstType()(EXEC(), 2, "fused-RS: the band ATOMIC lane"))
    self._emitFusedA2ABuildAtomic(module, pkt, pktBlock, flagAddrSgpr, sgpr(tmpSgpr + 1))
    ring.emitPlacePacket(module, kw, "FusedPeerGroupPtr", pktBlock, ATOMIC_PACKET_DWORDS, pendSgpr, None)
    module.add(self.getEdgeMovInstType()(EXEC(), -1, "fused-RS: end of the band ATOMIC lane"))
    module.add(self.getEdgeMovInstType()(EXEC(), 1, "fused-RS: back to lane 0"))
    kw.sgprPool.checkIn(flagAddrSgpr)

  def _emitFusedA2ABuildAtomic(self, module, pkt, pktBlock, dstAddrSgpr, addend=1):
    """The ATOMIC packet adding `addend` to the 2-SGPR target, into pktBlock: SGPRs, or on
    gfx1250 the VGPRs of the active lanes."""
    if not pkt.gfx1250:
      assert addend == 1, addend
      pkt.emitBuildAtomicPacket(module, pktBlock, dstAddrSgpr)
      return
    pkt.emitBuildAtomicPacketUniformV(module, pktBlock, addend)
    module.add(VMovB32(dst=vgpr(pktBlock + SIGNAL_DW_ADDR), src=sgpr(dstAddrSgpr),
                       comment="ATOMIC DW1: addr lo"))
    module.add(VMovB32(dst=vgpr(pktBlock + SIGNAL_DW_ADDR + 1), src=sgpr(dstAddrSgpr + 1),
                       comment="ATOMIC DW2: addr hi"))

  def _emitFusedA2ABuildCopyV(self, module, pkt, vPkt, srcBaseSgpr, dstBaseSgpr,
                              srcPitchS, sliceS, dstPitchS, rectYS):
    """emitBuildCopyPacket's fields as a VGPR packet in the active lanes;
    dstPitchS is also rect_x."""
    kw = self.parentWriter
    vFld = kw.vgprPool.checkOut(4, tag="fusedA2A_sdmaFields")
    for i, (s, what) in enumerate(((srcPitchS, "src_pitch"), (sliceS, "slice"),
                                   (dstPitchS, "dst_pitch, rect_x"), (rectYS, "rect_y"))):
      module.add(VMovB32(dst=vgpr(vFld + i), src=sgpr(s), comment=what))
    pkt.emitBuildCopyPacketUniformV(module, vPkt, vFld, vFld + 1, dstPitchV=vFld + 2)
    pkt.emitBuildCopyRectV(module, vPkt, vFld + 2, vFld + 3)
    kw.vgprPool.checkIn(vFld)
    for dw, baseS, what in ((COPY_DW_SRC, srcBaseSgpr, "srcBase"), (COPY_DW_DST, dstBaseSgpr, "dstBase")):
      module.add(VMovB32(dst=vgpr(vPkt + dw), src=sgpr(baseS), comment="SUBWIN DW%d: %s lo" % (dw, what)))
      module.add(VMovB32(dst=vgpr(vPkt + dw + 1), src=sgpr(baseS + 1),
                         comment="SUBWIN DW%d: %s hi" % (dw + 1, what)))

  def _emitFusedA2ACounterInc(self, module, dstSgpr, baseSgpr, offset, what, comment,
                              scope=CacheScope.SCOPE_DEV):
    """dstSgpr = atomic_inc(*(baseSgpr + offset)) with dstSgpr's value as the wrap
    limit, returning the pre-op value. scope applies to the VMEM form only.
    The VMEM form needs a single active lane."""
    kw = self.parentWriter
    if kw.states.asmCaps["HasSAtomic"]:
      module.add(SAtomicInc(dst=sgpr(dstSgpr), base=sgpr(baseSgpr, 2), soffset=hex(offset),
                            smem=SMEMModifiers(glc=True), comment=comment))
      module.add(SWaitCnt(kmcnt=0, comment="fused-A2A: wait %s atomic return (SMEM -> lgkmcnt)" % what))
      return
    vOff  = kw.vgprPool.checkOut(1, tag="fusedA2A_counterOff")
    vData = kw.vgprPool.checkOut(1, tag="fusedA2A_counterData")
    vRet  = kw.vgprPool.checkOut(1, tag="fusedA2A_counterRet")
    module.add(VMovB32(dst=vgpr(vOff), src=0, comment="no lane offset"))
    module.add(VMovB32(dst=vgpr(vData), src=sgpr(dstSgpr), comment="wrap limit"))
    module.add(GlobalAtomicIncU32Saddr(dst=vgpr(vRet), vaddr=vgpr(vOff), data=vgpr(vData),
                                       saddr=sgpr(baseSgpr, 2),
                                       modifier=GLOBALModifiers(offset=offset, scope=scope),
                                       comment=comment))
    module.add(SWaitCnt(vlcnt=0, comment="fused-A2A: wait %s atomic return" % what))
    module.add(VReadfirstlaneB32(dst=sgpr(dstSgpr), src=vgpr(vRet), comment="pre-op"))
    for v in (vRet, vData, vOff):
      kw.vgprPool.checkIn(v)

  def _emitFusedA2AWave0Election(self, module, skipLabelName):
    """Elect wave 0 as the work-group's single writer, then narrow EXEC to lane 0.

    EXEC is all-ones on entry (VReadfirstlaneB32(Serial) needs lane 0 active) and
    stays narrowed until the restore after the handshake, covering the DRAIN polls.
    On gfx9 the counter atomics under it are SMEM and ignore EXEC; on gfx1250
    they are VMEM and run in lane 0.
    """
    kw = self.parentWriter
    serialSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_hsSerial", preventOverflow=False)
    module.add(VReadfirstlaneB32(dst=sgpr(serialSgpr), src=vgpr("Serial"),
                                 comment="wave 0 elects the WG's single writer"))
    module.add(SCmpEQU32(src0=sgpr(serialSgpr), src1=0, comment="wave 0?"))
    kw.sgprPool.checkIn(serialSgpr)
    module.add(SCBranchSCC0(labelName=skipLabelName,
                            comment="non-wave-0 -> skip (single writer per WG)"))
    module.add(self.getEdgeMovInstType()(EXEC(), 1,
               "fused-A2A: isolate lane 0 so the atomic fires once per WG"))

  def _emitFusedA2ACounter2Election(self, module, dstRankSgpr, tmpSgpr, notLastLabelName):
    """counter2[dstRankSgpr] elects this card's last COPY submitter to that rank; every other work-group
    branches to notLastLabelName. tmpSgpr: 1 scratch SGPR."""
    kw = self.parentWriter
    counter2PtrSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_hsCounter2Ptr", preventOverflow=False)
    c2Limit         = kw.sgprPool.checkOut(1, tag="fusedA2A_hsCounter2Limit", preventOverflow=False)
    module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=sgpr(dstRankSgpr), shiftHex=2,
                              comment="dst_rank * 4 (u32 counter byte offset)"))
    module.add(SAddU32(dst=sgpr(counter2PtrSgpr), src0=sgpr("FusedCounterPtr"), src1=sgpr(tmpSgpr),
                       comment="counter2[dst_rank] lo = counter_ptr + dst_rank*4"))
    module.add(SAddCU32(dst=sgpr(counter2PtrSgpr + 1), src0=sgpr("FusedCounterPtr+1"), src1=0,
                        comment="counter2[dst_rank] hi (carry)"))
    module.add(SSubU32(dst=sgpr(c2Limit), src0=sgpr("FusedTokenTiles"), src1=1,
                       comment="wrap limit = tokenTiles - 1"))
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=sgpr(c2Limit),
                       comment="SDATA in = limit; the atomic overwrites it with the pre-op value"))
    self._emitFusedA2ACounterInc(module, tmpSgpr, counter2PtrSgpr, FUSED_A2A_COUNTER2_OFFSET, "counter2",
                                 "old2 = atomic_inc(counter2[dst_rank]), wrap at tokenTiles-1, return pre-op")
    kw.sgprPool.checkIn(counter2PtrSgpr)
    module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=sgpr(c2Limit),
                         comment="pre-op == tokenTiles-1? (this card's last packet to dst_rank)"))
    kw.sgprPool.checkIn(c2Limit)
    module.add(SCBranchSCC0(labelName=notLastLabelName,
                            comment="not the last submitter for dst_rank -> skip the "
                                    "queue-tail ATOMICs"))

  def _emitFusedA2ADrainRecv(self, module, flagBaseSgpr, want, pollLabel, vPollOff, vPollVal):
    """DRAIN inbound, under an EXEC of one lane per flag slot: poll the flag block at flagBaseSgpr until
    every lane's slot reads `want` (1 or an SGPR), clear those slots and return to lane 0."""
    kw = self.parentWriter
    gfx1250 = kw.states.version[:2] == (12, 5)
    # lane j polls slot j: voffset = j*4, saddr = peer_flagPtr[my_rank].  Serial is the
    # thread id within the WG, so for wave 0 lane j it is exactly j.  The saddr form
    # keeps the per-lane part a single 32-bit offset -- no 64-bit vector add, and VCC
    # stays free for the reduction below.
    pollOff = VLShiftLeftB32(dst=vgpr(vPollOff), shiftHex=2, src=vgpr("Serial"),
                             comment="lane j -> self flag slot byte offset j*4")
    # gfx1250: emitted inside the poll loop.
    if not gfx1250:
      module.add(pollOff)
    # spin: system-scope load (sc0 sc1) bypasses this card's stale L2 to read the HBM
    # truth accumulated by the SDMA engines.  v_cmp_ne sets one VCC bit per lane that
    # is NOT yet complete -- inactive lanes contribute 0, so lanes past W-1 cannot
    # hold the barrier -- and vccnz loops while any of the W is short.
    module.add(pollLabel)
    if gfx1250:
      module.add(pollOff)
    module.add(GlobalLoadB32(
      dst=vgpr(vPollVal), vaddr=vgpr(vPollOff), saddr=sgpr(flagBaseSgpr, 2),
      modifier=SdmaRingEmitter.sysModifier(gfx1250, isStore=False),
      comment="poll self flag[lane] low dword (system scope, sc0 sc1)"))
    module.add(SWaitCnt(vlcnt=0, comment="fused-A2A: wait poll load"))
    module.add(VCmpNeU32(VCC(), want, vgpr(vPollVal),
                         comment="any lane's flag != %s? (peer still sending)" % want))
    module.add(SCBranchVCCNZ(labelName=pollLabel.getLabelName(),
                             comment="some peer incomplete -> spin (poll again)"))

    # Still one lane per slot, and vPollOff still holds lane j's byte offset.
    module.add(VMovB32(dst=vgpr(vPollVal), src=0, comment="fused-A2A: zero for the flag clear"))
    module.add(GlobalStoreB32(
      vaddr=vgpr(vPollOff), src=vgpr(vPollVal), saddr=sgpr(flagBaseSgpr, 2),
      modifier=SdmaRingEmitter.sysModifier(gfx1250, isStore=True),
      comment="clear self flag[lane] (system scope, sc0 sc1)"))

    # Back to a single lane so the whole single-writer region has one EXEC width;
    # afterLabel then restores full EXEC for the vector code that follows.
    module.add(self.getEdgeMovInstType()(EXEC(), 1, "fused-A2A: back to lane 0 after the DRAIN poll"))

  def _emitFusedA2ADrainSend(self, module, flagBaseSgpr, drainSgpr, bitSgpr, wSgpr, vPollOff, vPollVal, others=False):
    """DRAIN outbound, under DRAIN_SEND of drainSgpr: poll the outbound counter of the flag block at
    flagBaseSgpr until it reads W (wSgpr), or with `others` W - 1 (wSgpr is decremented), then clear it.
    bitSgpr: 1 scratch SGPR, or drainSgpr."""
    kw = self.parentWriter
    gfx1250 = kw.states.version[:2] == (12, 5)
    target = "W - 1" if others else "W"
    skipSendLabel = Label(kw.labels.getNameInc("fusedA2A_drain_skipsend"),
                          "fused-A2A: DRAIN_SEND clear -> skip the outbound segment")
    sendPollLabel = Label(kw.labels.getNameInc("fusedA2A_drain_sendpoll"),
                          "fused-A2A: drainSend poll the outbound counter until == %s" % target)
    module.add(SAndB32(dst=sgpr(bitSgpr), src0=sgpr(drainSgpr), src1=FUSED_A2A_DRAIN_SEND,
                       comment="FusedDrain & DRAIN_SEND"))
    module.add(SCmpEQU32(src0=sgpr(bitSgpr), src1=0, comment="DRAIN_SEND clear?"))
    module.add(SCBranchSCC1(labelName=skipSendLabel.getLabelName(),
                            comment="DRAIN_SEND clear -> skip the outbound poll"))
    if others:
      module.add(SSubU32(dst=sgpr(wSgpr), src0=sgpr(wSgpr), src1=1, comment="outbound target = W - 1"))

    module.add(VMovB32(dst=vgpr(vPollOff), src=0, comment="voffset = 0 (single counter)"))
    module.add(sendPollLabel)
    module.add(GlobalLoadB32(
      dst=vgpr(vPollVal), vaddr=vgpr(vPollOff), saddr=sgpr(flagBaseSgpr, 2),
      modifier=SdmaRingEmitter.sysModifier(gfx1250, FUSED_A2A_OUTBOUND_OFFSET, isStore=False),
      comment="poll the outbound counter (system scope, sc0 sc1)"))
    module.add(SWaitCnt(vlcnt=0, comment="fused-A2A: wait outbound poll load"))
    module.add(VCmpNeU32(VCC(), vgpr(vPollVal), sgpr(wSgpr),
                         comment="outbound != %s? (a queue is still reading D)" % target))
    module.add(SCBranchVCCNZ(labelName=sendPollLabel.getLabelName(),
                             comment="some queue incomplete -> spin (poll again)"))

    module.add(VMovB32(dst=vgpr(vPollVal), src=0, comment="fused-A2A: zero for the outbound clear"))
    module.add(GlobalStoreB32(
      vaddr=vgpr(vPollOff), src=vgpr(vPollVal), saddr=sgpr(flagBaseSgpr, 2),
      modifier=SdmaRingEmitter.sysModifier(gfx1250, FUSED_A2A_OUTBOUND_OFFSET, isStore=True),
      comment="clear the outbound counter (system scope, sc0 sc1)"))

    module.add(skipSendLabel)

  def _emitFusedA2ADirectBlock(self, module, direct, numStores):
    """Inline tail of a direct-store batch (s_cmp_lg DwStep, 0; s_cbranch_scc1 to the cold block;
    return label) and its cold block, appended to direct.coldBlocks: the batch's D stores in D order
    into SrdRecv at DwLane + c1*DwStep, offset c0*bpe, ending with s_branch to the return label."""
    kw = self.parentWriter
    recs = self._fusedA2ADirectRecs
    assert recs and len(recs) == numStores, \
      "%d D stores recorded for the direct stores, %d issued" % (len(recs), numStores)
    blkLabel = Label("%s_blk_%d" % (direct.labelBase, self.batchIdx), "fused-A2A: direct stores of batch %d" % self.batchIdx)
    retLabel = Label("%s_ret_%d" % (direct.labelBase, self.batchIdx), "")
    module.add(SCmpLgU32(src0=sgpr(direct.dwStep), src1=0, comment="direct peer?"))
    module.add(SCBranchSCC1(labelName=blkLabel.getLabelName(), comment="direct stores"))
    module.add(retLabel)

    numRowVgprs = max(2, min(4, kw.vgprPool.available()))
    rowVgprs = [kw.vgprPool.checkOut(1, tag="fusedA2A_dwRow") for _ in range(numRowVgprs)]
    rowSgprs = kw.sgprPool.checkOut(2, tag="fusedA2A_dwRow", preventOverflow=False)
    bpe = kw.states.bpeCexternal
    setups, addrs = [], []
    prevC1, numRows = None, 0
    for addrCalc, _sumIdx, _elementIdx in recs:
      c1 = addrCalc.coordOffset1
      setup = None
      if c1 != prevC1 and c1 == 0:
        addr = direct.dwLane
      elif c1 != prevC1:
        addr, rowS = rowVgprs[numRows % numRowVgprs], rowSgprs + numRows % 2
        setup = Module("fusedA2A_dwRow")
        setup.add(SMulI32(dst=sgpr(rowS), src0=sgpr(direct.dwStep), src1=c1, comment="c1 * DwStep"))
        setup.add(VAddU32(dst=vgpr(addr), src0=sgpr(rowS), src1=vgpr(direct.dwLane), comment="DwLane + c1 * DwStep"))
        numRows += 1
      prevC1 = c1
      setups.append(setup)
      addrs.append(addr)

    cold = Module("fusedA2A_dwCold")
    cold.add(blkLabel)
    if setups[0] is not None:
      cold.add(setups[0])
    for k, (addrCalc, sumIdx, elementIdx) in enumerate(recs):
      if k + 1 < len(recs) and setups[k + 1] is not None:
        cold.add(setups[k + 1])
      cold.add(kw.addStore(self.kernel, self.ss, 'D', addrCalc, sumIdx, self.tmpS01, self.edge, elementIdx,
                           self.batchIdx, comment="store recv", recv=(addrs[k], addrCalc.coordOffset0 * bpe)))
    cold.add(SBranch(labelName=retLabel.getLabelName(), comment="back to batch %d" % self.batchIdx))
    for v in rowVgprs:
      kw.vgprPool.checkIn(v)
    kw.sgprPool.checkIn(rowSgprs)
    direct.coldBlocks.append(cold)

  def _emitFusedA2AHandshake(self, module: Module, dstRankSgpr=None):
    """Emit the once-per-WG cross-card handshake for PUSH work-groups: wait for
    this WG's stores, elect one lane, bump the per-(dst_rank, token-tile) counter,
    submit the SDMA COPY on election, close the queue to dst_rank after its last
    COPY, then the grid-wide counter3 tally elects the DRAIN owner.  See the
    inline comments at each step below for the per-step invariants.

    dstRankSgpr: an SGPR already holding dst_rank, with FusedPeerGroupPtr at its
    peer group (FusedA2ADirect.takeDstRank), checked in here; None scans for it."""
    kw = self.parentWriter
    module.addComment2("fused-A2A cross-card handshake: counter election + SDMA packet submit + DRAIN")

    afterLabel = Label(kw.labels.getNameInc("fusedA2A_handshake_after"),
                       "fused-A2A: after handshake (non-wave-0 skips)")
    skipReleaseLabel = Label(kw.labels.getNameInc("fusedA2A_handshake_notlast"),
                             "fused-A2A: not the last WG for (dst_rank, token-tile) -> skip release")
    counter3Label = Label(kw.labels.getNameInc("fusedA2A_counter3"),
                          "fused-A2A: grid-wide counter3 tally (every WG, PUSH and local)")
    localTallyLabel = Label(kw.labels.getNameInc("fusedA2A_local_tally"),
                            "fused-A2A: local WG -> wave-0 election only, then the tally")

    # --- The gate and the three preamble blocks are built as sub-Modules so the
    #     emission order below reads as the structure it implements.  Sub-Modules
    #     render transparently. ---
    layout = fusedA2AKernArgLayout()
    fusedBase = kw.states.fusedA2AKernArgBase
    mt0 = self.kernel["MacroTile0"]
    log2mt0 = int(log2(mt0))
    mt1 = self.kernel["MacroTile1"]
    log2mt1 = int(log2(mt1))

    # The same gate the store dispatch uses.  amTilesSgpr stays live past it: the
    # DRAIN guard below reuses this exact value, so AM_tiles has one definition
    # rather than two that can drift.
    gateModule = Module("fusedA2A_hsPushGate")
    amTilesSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_hsAmTiles", preventOverflow=False)
    emitFusedA2AGate(gateModule, kw, localTallyLabel.getLabelName(), amTilesSgpr)

    preModule = Module("fusedA2A_hsPreamble")
    # Restore full EXEC: the store loop may leave a partial edge mask, but the
    # wave-0 election on BOTH paths reads VReadfirstlaneB32(Serial), which needs
    # lane 0 active.  This restore is common to both PUSH and local work-groups.
    preModule.add(self.getEdgeMovInstType()(EXEC(), -1, "fused-A2A: full exec before wave-0 election"))

    # --- kernarg reads: my_rank, target, n_shard.  layout / fusedBase already bound
    #     above for the PUSH gate.  PUSH-only: these feed steps (3)-(6), and a local
    #     WG has branched to the counter3 tally before reaching them. ---
    argModule = Module("fusedA2A_hsArgs")
    myRankSgpr     = kw.sgprPool.checkOut(1, tag="fusedA2A_hsMyRank", preventOverflow=False)
    targetSgpr     = kw.sgprPool.checkOut(1, tag="fusedA2A_hsTarget", preventOverflow=False)
    nShardSgpr     = "FusedNShard"      # persistent, latched in the prologue
    tokenTilesSgpr = "FusedTokenTiles"  # persistent, latched in the prologue
    argModule.add(kw.argLoader.loadKernArg(myRankSgpr, "KernArgAddress",
      sgprOffset=hex(fusedBase + layout["FusedMyRank"]), dword=1))

    # counter_ptr (dword=2) into an aligned pair.
    counterPtrSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_hsCounterPtr", preventOverflow=False)
    argModule.add(kw.argLoader.loadKernArg(counterPtrSgpr, "KernArgAddress",
      sgprOffset=hex(fusedBase + layout["counter_ptr"]), dword=2))
    argModule.add(SWaitCnt(kmcnt=0, comment="wait FusedMyRank/counter_ptr"))
    # Election target: the feature-tiles of ONE token-tile row in one rank's shard,
    # since the counter is per (dst_rank, token-tile) pair.  Held as tilesPerRank-1,
    # the S_ATOMIC_INC wrap limit.
    argModule.add(SLShiftRightB32(dst=sgpr(targetSgpr), shiftHex=log2mt0, src=sgpr(nShardSgpr),
                                  comment=f"tilesPerRank = FusedNShard >> log2(MT0={mt0})"))
    ck = fusedA2ATilesPerBand(self.kernel)
    bandSgpr = "WorkGroup1"
    if ck > 1:
      band = mt1 * ck
      bandSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_hsBand", preventOverflow=False)
      bandTilesSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_hsBandTiles", preventOverflow=False)
      argModule.add(SLShiftRightB32(dst=sgpr(bandSgpr), shiftHex=int(log2(ck)), src=sgpr("WorkGroup1"),
                                    comment=f"band = WorkGroup1 >> log2({ck})"))
      argModule.add(SLShiftLeftB32(dst=sgpr(bandTilesSgpr), shiftHex=int(log2(band)), src=sgpr(bandSgpr),
                                   comment=f"band row = band * {band}"))
      argModule.add(SSubU32(dst=sgpr(bandTilesSgpr), src0=sgpr("SizesFree+1"), src1=sgpr(bandTilesSgpr),
                            comment="N - band row"))
      argModule.add(SMinU32(dst=sgpr(bandTilesSgpr), src0=sgpr(bandTilesSgpr), src1=band,
                            comment=f"rows in this band = min({band}, N - band row)"))
      argModule.add(SAddU32(dst=sgpr(bandTilesSgpr), src0=sgpr(bandTilesSgpr), src1=mt1 - 1,
                            comment="token-tiles in this band = ceil(rows / MT1)"))
      argModule.add(SLShiftRightB32(dst=sgpr(bandTilesSgpr), shiftHex=log2mt1, src=sgpr(bandTilesSgpr),
                                    comment=f">> log2(MT1={mt1})"))
      argModule.add(SMulI32(dst=sgpr(targetSgpr), src0=sgpr(targetSgpr), src1=sgpr(bandTilesSgpr),
                            comment="tilesPerRank * token-tiles in this band"))
      kw.sgprPool.checkIn(bandTilesSgpr)
    argModule.add(SSubU32(dst=sgpr(targetSgpr), src0=sgpr(targetSgpr), src1=1,
                          comment="wrap limit = tilesPerRank - 1" if ck == 1
                                  else "wrap limit = WGs in (dst_rank, band) - 1"))

    # --- switch-load peer flag/recv bases for dst_rank + numeric dst_rank. ---
    flagBaseSgpr = kw.sgprPool.checkOutAligned(4, 4, tag="fusedA2A_hsFlagBase", preventOverflow=False)
    scanDstRank  = dstRankSgpr is None
    if scanDstRank:
      dstRankSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_hsDstRank", preventOverflow=False)
    tmpSgpr2     = kw.sgprPool.checkOut(2, tag="fusedA2A_hsSwitchTmp", preventOverflow=False)
    if scanDstRank:
      self._fusedA2ALoadFlagBaseAndRank(argModule, flagBaseSgpr, dstRankSgpr, nShardSgpr, tmpSgpr2)
    else:
      fusedA2ALoadFlagBase(argModule, kw, flagBaseSgpr, "FusedPeerGroupPtr")

    # (1)+(2) are PUSH-ONLY: local work-groups skip the store wait and the barrier,
    # since the tally only needs a once-per-WG election, not proof the stores are
    # in HBM (that gates the SDMA submit in step (5)).  The gate sits above the
    # barrier because s_barrier must be reached by every wave or the work-group
    # hangs; WorkGroup0 is work-group-uniform, so every wave of a local WG skips
    # it together.
    syncModule = Module("fusedA2A_hsSync")
    # Each wave retires its own stores, THEN the barrier joins them. The other order
    # lets the SDMA engine read a band that is not yet in HBM.
    syncModule.add(SWaitCnt(vscnt=0, comment="fused-A2A: my A2A stores (sc1) are in HBM before the counter (spec 2.3 step 2)"))
    syncModule.add(SBarrier(comment="fused-A2A SDMA handshake sync: all waves done before counter election"))
    self._emitFusedA2AWave0Election(syncModule, afterLabel.getLabelName())

    # The local path takes the same election, minus the store wait and the barrier:
    # the tally does not need proof the stores landed, only one increment per WG.
    localSyncModule = Module("fusedA2A_hsLocalSync")
    self._emitFusedA2AWave0Election(localSyncModule, afterLabel.getLabelName())

    # Gate SECOND, right after the EXEC restore: everything below it that a local WG
    # would otherwise walk is PUSH-only work.
    #
    # argModule must stay BEHIND the gate, because its kernarg reads feed steps
    # (3)-(6) and a local WG has to branch over them, not execute them.
    module.add(preModule)
    module.add(gateModule)
    module.add(syncModule)
    module.add(argModule)

    # (3) counter slot = (dst_rank, j) with j = WorkGroup1 (the token-tile index): the
    # counter array is W*tokenTiles u32 entries at index dst_rank*tokenTiles + j, past
    # the block's fixed-size regions (FUSED_A2A_COUNTER1_OFFSET).  The
    # finer grain matters for overlap: the 10 producer WGs of one (p,j) packet are
    # consecutive in the WG launch order (linear id = WG0 + WG1*mTiles, WGM=1), so slot
    # (p,j) completes early instead of only at grid drain as the per-peer counter did.
    module.add(SMulI32(dst=sgpr(tmpSgpr2), src0=sgpr(dstRankSgpr), src1=sgpr(tokenTilesSgpr),
                       comment="dst_rank * tokenTiles"))
    module.add(SAddU32(dst=sgpr(tmpSgpr2), src0=sgpr(tmpSgpr2), src1=sgpr(bandSgpr),
                       comment="counter index = dst_rank*tokenTiles + j (j = WorkGroup1)" if ck == 1
                               else "counter index = dst_rank*bands + band"))
    module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr2), src=sgpr(tmpSgpr2), shiftHex=2,
                              comment="* 4 (u32 counter byte offset)"))
    module.add(SAddU32(dst=sgpr(counterPtrSgpr), src0=sgpr(counterPtrSgpr), src1=sgpr(tmpSgpr2),
                       comment="counter[dst_rank][j] lo = counter_ptr + (dst_rank*tokenTiles+j)*4"))
    module.add(SAddCU32(dst=sgpr(counterPtrSgpr + 1), src0=sgpr(counterPtrSgpr + 1), src1=0,
                        comment="counter[dst_rank][j] hi (carry)"))
    module.add(SMovB32(dst=sgpr(tmpSgpr2), src=sgpr(targetSgpr),
                       comment="SDATA in = limit; the atomic overwrites it with the pre-op value"))
    self._emitFusedA2ACounterInc(module, tmpSgpr2, counterPtrSgpr, FUSED_A2A_COUNTER1_OFFSET, "counter",
                                 "old = atomic_inc(counter[dst_rank][j]), wrap at tilesPerRank-1, return pre-op")

    # (4) last WG for (dst_rank, j) iff the pre-op value is the wrap limit; else skip the release.
    module.add(SCmpEQU32(src0=sgpr(tmpSgpr2), src1=sgpr(targetSgpr),
                         comment="pre-op == tilesPerRank-1? (last WG for (dst_rank, j))"))
    module.add(SCBranchSCC0(labelName=skipReleaseLabel.getLabelName(),
                            comment="not the last WG -> skip the SDMA submit"))

    # (5) elected last WG for (dst_rank, j): hand the band to the SDMA engine.
    gfx1250 = kw.states.version[:2] == (12, 5)
    if gfx1250:
      directNoCopyLabel = Label(kw.labels.getNameInc("fusedA2A_direct_nocopy"),
                                "fused-A2A: no queue to dst_rank -> no SDMA COPY")
      dstQueueSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_hsDstQueue", preventOverflow=False)
      module.add(SLoadB64(dst=sgpr(dstQueueSgpr, 2), base=sgpr("KernArgAddress", 2),
                          soffset=sgpr("FusedPeerGroupPtr"),
                          smem=SMEMModifiers(offset=fusedBase + layout["peer_0_flagPtr"] + OFF_queueBuf),
                          comment="peer_queueBuf[dst_rank]"))
      module.add(SWaitCnt(kmcnt=0, comment="wait peer_queueBuf[dst_rank]"))
      module.add(SCmpEQU64(src0=sgpr(dstQueueSgpr, 2), src1=0, comment="no queue to dst_rank?"))
      module.add(SCBranchSCC1(labelName=directNoCopyLabel.getLabelName(),
                              comment="no queue -> skip the SDMA submit"))
    self._emitFusedA2ASdmaIssue(module, dstRankSgpr, myRankSgpr, nShardSgpr,
                                flagBaseSgpr, tmpSgpr2, bandSgpr, mt1 * ck)
    if gfx1250:
      module.add(directNoCopyLabel)
    if ck > 1:
      kw.sgprPool.checkIn(bandSgpr)

    # (6) per-peer counter: elects the work-group that puts the queue-tail ATOMICs on this
    # card's queue to dst_rank, the one whose increment reads back tokenTiles-1. counter2 is a
    # MAX_RANKS-entry u32 array at FUSED_A2A_COUNTER2_OFFSET in the counter block. Incremented
    # only after _emitFusedA2ASdmaIssue returns, so the tail ATOMICs land behind every COPY.
    self._emitFusedA2ACounter2Election(module, dstRankSgpr, tmpSgpr2, skipReleaseLabel.getLabelName())

    if gfx1250:
      directFlagLabel = Label(kw.labels.getNameInc("fusedA2A_direct_flag"),
                              "fused-A2A: no queue to dst_rank -> raise its flag slot and the outbound counter from the CU")
      module.add(SCmpEQU64(src0=sgpr(dstQueueSgpr, 2), src1=0, comment="no queue to dst_rank?"))
      kw.sgprPool.checkIn(dstQueueSgpr)
      module.add(SCBranchSCC1(labelName=directFlagLabel.getLabelName(),
                              comment="no queue -> no queue-tail ATOMICs"))
    self._emitFusedA2AQueueTailAtomics(module, dstRankSgpr, myRankSgpr,
                                       flagBaseSgpr, tmpSgpr2)
    if gfx1250:
      module.add(SBranch(labelName=skipReleaseLabel.getLabelName(),
                         comment="queue-tail ATOMICs submitted"))
      module.add(directFlagLabel)
      flagAddrSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_hsDirectFlagAddr", preventOverflow=False)
      self._fusedA2AComputeFlagAddr(module, flagBaseSgpr, myRankSgpr, flagAddrSgpr, tmpSgpr2,
                                    atomic="a global_atomic_inc_u32")
      module.add(SMovB32(dst=sgpr(tmpSgpr2), src=-1, comment="wrap limit 0xFFFFFFFF: plain +1"))
      self._emitFusedA2ACounterInc(module, tmpSgpr2, flagAddrSgpr, 0, "direct flag",
                                   "peer_flagPtr[dst_rank][my_rank] += 1",
                                   scope=CacheScope.SCOPE_SYS)
      selfBaseSgpr = kw.sgprPool.checkOutAligned(4, 4, tag="fusedA2A_hsSelfBase", preventOverflow=False)
      fusedA2ALoadFlagBaseByRank(module, self.parentWriter, selfBaseSgpr, myRankSgpr, tmpSgpr2)
      module.add(SMovB32(dst=sgpr(tmpSgpr2), src=-1, comment="wrap limit 0xFFFFFFFF: plain +1"))
      self._emitFusedA2ACounterInc(module, tmpSgpr2, selfBaseSgpr, FUSED_A2A_OUTBOUND_OFFSET,
                                   "direct outbound", "peer_flagPtr[my_rank][outbound] += 1",
                                   scope=CacheScope.SCOPE_SYS)
      kw.sgprPool.checkIn(selfBaseSgpr)
      kw.sgprPool.checkIn(flagAddrSgpr)

    module.add(skipReleaseLabel)
    # The PUSH path has already done its wave-0 election, so it jumps OVER the local
    # one rather than re-running it.
    module.add(SBranch(labelName=counter3Label.getLabelName(),
                       comment="PUSH path: already elected, skip the local-path election"))
    module.add(localTallyLabel)
    module.add(localSyncModule)

    # counter3: one u32 at FUSED_A2A_COUNTER3_OFFSET in the counter block (host
    # mirror: client/src/DeviceContext.cpp),
    # incremented by EVERY surviving WG -- PUSH WGs fall through the block above,
    # local WGs jump straight here from the PUSH gate.  The WG that takes it to
    # FusedTotalWGs is the globally last one; by then nothing else is queued, so
    # its DRAIN spin cannot starve a compute WG of its CU.
    #
    # The address comes from the prologue latch (emitFusedA2ACounterPtrLatch), not
    # from kernarg here.  This block is the ONLY code every surviving work-group in
    # the grid runs, so anything left in it is paid ~NumWorkGroups0*NumWorkGroups1
    # times per launch -- 1152 times at the champion N=4096 shape.
    module.add(counter3Label)
    self._emitFusedA2ACounter3Tally(module, afterLabel.getLabelName())

    # --- (i) DRAIN barrier: make kernel-exit == this card has
    # received all its incoming data.  The globally last WG waits until every one of
    # THIS card's W flag slots has reached 1.
    #
    # All W slots, not one: the owner is elected grid-wide and stands in for every
    # peer, so a per-peer predicate would release it as soon as one peer finished.
    #
    # Source j's queue to this card ends with one SDMA ATOMIC ADD_RTN_32 adding 1
    # to slot j, behind all of its COPYs, so "all of source j's data has landed"
    # is flag[j] == 1.
    #
    # On gfx1250 a source with no queue to this card adds that 1 with a CU atomic
    # instead.
    #
    # The p == my_rank slot is raised the same way (loopback queue, or the CU atomic
    # when there is none), so this card's own flag slot has a real producer and polling it
    # is neither a deadlock nor a special case.
    #
    # Gated at RUNTIME by the FusedDrain kernarg (a compile-time gate would fork the
    # fused kernel into drain-on/off variants).
    skipDrainLabel = Label(kw.labels.getNameInc("fusedA2A_drain_skip"),
                           "fused-A2A: FusedDrain==0 -> no drain barrier")
    skipRecvLabel  = Label(kw.labels.getNameInc("fusedA2A_drain_skiprecv"),
                           "fused-A2A: DRAIN_RECV clear -> skip the inbound segment")
    drainPollLabel = Label(kw.labels.getNameInc("fusedA2A_drain_poll"),
                           "fused-A2A: DRAIN poll all W self flags until each == 1")

    # runtime gate: FusedDrain == 0 -> skip the whole barrier.
    drainSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_drainFlag", preventOverflow=False)
    module.add(kw.argLoader.loadKernArg(drainSgpr, "KernArgAddress",
      sgprOffset=hex(fusedBase + layout["FusedDrain"]), dword=1))
    module.add(SWaitCnt(kmcnt=0, comment="wait FusedDrain"))
    module.add(SCmpEQU32(src0=sgpr(drainSgpr), src1=0, comment="FusedDrain == 0? (neither bit)"))
    module.add(SCBranchSCC1(labelName=skipDrainLabel.getLabelName(),
                            comment="FusedDrain==0 -> skip drain barrier"))

    # Second runtime gate: AM_tiles == 0 -> nothing to wait for.  No work-group
    # passes the PUSH gate on any card, so not one SDMA packet is submitted, every
    # flag slot and the outbound counter stay 0, and the owner would spin forever
    # on either poll.  This is the grid-wide form of the PUSH gate's own
    # predicate, reusing the value it already computed: WorkGroup0 has minimum 0,
    # so "some WG satisfies AM_tiles > WorkGroup0" is exactly "AM_tiles > 0".
    module.add(SCmpEQU32(src0=sgpr(amTilesSgpr), src1=0,
                         comment="AM_tiles == 0? (no PUSH WG -> no packet -> no signal)"))
    kw.sgprPool.checkIn(amTilesSgpr)
    module.add(SCBranchSCC1(labelName=skipDrainLabel.getLabelName(),
                            comment="AM_tiles==0 -> nothing will ever raise a flag or the "
                                    "outbound counter, skip drain barrier"))

    # self flag base = peer_flagPtr[my_rank] (THIS card's own flag buffer).  Loaded here
    # rather than reused from argModule: the winner is frequently a LOCAL WG, which
    # branched past argModule at the PUSH gate and has none of its values live.
    drainRankSgpr = kw.sgprPool.checkOut(1, tag="fusedA2A_drainMyRank", preventOverflow=False)
    drainFlagBase = kw.sgprPool.checkOutAligned(4, 4, tag="fusedA2A_drainFlagBase", preventOverflow=False)
    drainTmp      = kw.sgprPool.checkOutAligned(2, 2, tag="fusedA2A_drainTmp", preventOverflow=False)
    drainTmp2     = kw.sgprPool.checkOut(1, tag="fusedA2A_drainGroup", preventOverflow=False)
    drainBitSgpr  = kw.sgprPool.checkOut(1, tag="fusedA2A_drainBit", preventOverflow=False)
    # W is read HERE, past both the election and the FusedDrain gate, because the
    # mask below and both poll predicates are its only remaining readers and exactly
    # one work-group in the grid reaches them.
    c3WSgpr  = kw.sgprPool.checkOut(1, tag="fusedA2A_c3W", preventOverflow=False)
    vPollOff = kw.vgprPool.checkOut(1, tag="fusedA2A_drainPollOff")
    vPollVal = kw.vgprPool.checkOut(1, tag="fusedA2A_drainPollVal")
    module.add(kw.argLoader.loadKernArg(drainRankSgpr, "KernArgAddress",
      sgprOffset=hex(fusedBase + layout["FusedMyRank"]), dword=1))
    module.add(kw.argLoader.loadKernArg(c3WSgpr, "KernArgAddress",
      sgprOffset=hex(fusedBase + layout["FusedW"]), dword=1))
    module.add(SWaitCnt(kmcnt=0, comment="wait FusedMyRank/FusedW"))
    fusedA2ALoadFlagBaseByRank(module, self.parentWriter, drainFlagBase, drainRankSgpr, drainTmp2)
    kw.sgprPool.checkIn(drainRankSgpr)

    module.add(SAndB32(dst=sgpr(drainBitSgpr), src0=sgpr(drainSgpr), src1=FUSED_A2A_DRAIN_RECV,
                       comment="FusedDrain & DRAIN_RECV"))
    module.add(SCmpEQU32(src0=sgpr(drainBitSgpr), src1=0, comment="DRAIN_RECV clear?"))
    module.add(SCBranchSCC1(labelName=skipRecvLabel.getLabelName(),
                            comment="DRAIN_RECV clear -> skip the inbound poll"))

    # EXEC must cover W lanes for the poll: everything above ran at EXEC=1, but a
    # vector load issued at that width would see lane 0 only, and VCCZ would look
    # like a working barrier while releasing the DRAIN as soon as the FIRST peer's
    # slot filled.  One S_BFM_B32/B64 builds the W-lane mask ((1 << W) - 1) at
    # offset 0.  See Signature.py's FUSED_A2A_MAX_RANKS comment for why the S_BFM
    # width field bounds W to 31 and why that bound must not silently drift.
    maskReg  = sgpr(drainTmp) if self.wavelen == 32 else sgpr(drainTmp, 2)
    maskInst = SBfmMask
    module.add(maskInst(dst=maskReg, src0=sgpr(c3WSgpr), src1=0,
                        comment="fused-A2A: (1 << W) - 1, one lane per peer flag slot"))
    module.add(self.getEdgeMovInstType()(dst=EXEC(), src=maskReg,
                        comment="fused-A2A: widen EXEC to W lanes for the DRAIN poll"))

    self._emitFusedA2ADrainRecv(module, drainFlagBase, 1, drainPollLabel, vPollOff, vPollVal)
    module.add(skipRecvLabel)

    self._emitFusedA2ADrainSend(module, drainFlagBase, drainSgpr, drainBitSgpr, c3WSgpr, vPollOff, vPollVal)
    module.add(skipDrainLabel)
    kw.sgprPool.checkIn(c3WSgpr)
    kw.sgprPool.checkIn(drainBitSgpr)
    kw.sgprPool.checkIn(drainSgpr)
    kw.sgprPool.checkIn(drainTmp2)
    kw.sgprPool.checkIn(drainTmp)
    kw.sgprPool.checkIn(drainFlagBase)

    kw.vgprPool.checkIn(vPollVal)
    kw.vgprPool.checkIn(vPollOff)
    kw.sgprPool.checkIn(tmpSgpr2)
    kw.sgprPool.checkIn(dstRankSgpr)
    kw.sgprPool.checkIn(flagBaseSgpr)
    kw.sgprPool.checkIn(counterPtrSgpr)
    kw.sgprPool.checkIn(targetSgpr)
    kw.sgprPool.checkIn(myRankSgpr)

    SdmaRingEmitter.emitClearCursors(module, kw, "FusedCounterPtr", FUSED_A2A_CURSOR_BYTES)

    # Restore full EXEC for the CLS look-ahead after the handshake (emit():
    # emitCoord1Advance issues a vector VAddCOU32 on coord1).  It sits AFTER
    # afterLabel because the counter3 tally branches there with EXEC already
    # narrowed to lane 0, so that edge needs the restore too; the wave-0 edge
    # arrives all-ones and re-restoring is a no-op.
    module.add(afterLabel)
    module.add(self.getEdgeMovInstType()(EXEC(), -1, "fused-A2A: restore full exec after single-lane handshake"))

  def _emitFusedRSRecvAdd(self, module: Module):
    """FusedA2A=GemmRS RECV pass: for each source src != myRank, load the batch's elements of
    receive slot src into elementDataRecv and add them, as FP32, to the batch's values. The slot is read
    through SrdD + FusedRSRecvDelta + src*segN*M*2 with D's address VGPRs, offsets and row steps."""
    kw = self.parentWriter
    rankW, delta = kw.states.fusedRSRecvSgprs
    nElements = len(self.batchElements)
    bps = int(self.kernel["ProblemType"]["DestDataType"].numBytes() * self.gwvw)
    srcSgpr = kw.sgprPool.checkOut(1, tag="fusedRS_recvSrc", preventOverflow=False)
    offSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedRS_recvOff", preventOverflow=False)
    srdSgpr = kw.sgprPool.checkOutAligned(4, 4, tag="fusedRS_recvSrd", preventOverflow=False)
    loopLabel = Label(kw.labels.getNameInc("fusedRS_recv_src"), "")
    nextLabel = Label(kw.labels.getNameInc("fusedRS_recv_next"), "")
    module.addComment1("fused-RS RECV: add the other sources' receive slots")
    module.add(SMovB32(dst=sgpr(srcSgpr), src=0, comment="fused-RS: src = 0"))
    module.add(SMovB64(dst=sgpr(srdSgpr + 2, 2), src=sgpr("SrdD+2", 2), comment="fused-RS: D's limit and flags"))
    module.add(loopLabel)
    module.add(SCmpEQU32(src0=sgpr(srcSgpr), src1=sgpr(rankW), comment="fused-RS: src == myRank?"))
    module.add(SCBranchSCC1(labelName=nextLabel.getLabelName(), comment="fused-RS: skip the own slot"))
    fusedRSSlotBytes(module, offSgpr, srcSgpr, "src")
    module.add(SAddU32(dst=sgpr(offSgpr), src0=sgpr(offSgpr), src1=sgpr(delta), comment="fused-RS: + FusedRSRecvDelta (lo)"))
    module.add(SAddCU32(dst=sgpr(offSgpr + 1), src0=sgpr(offSgpr + 1), src1=sgpr(delta + 1),
                        comment="fused-RS: + FusedRSRecvDelta (hi)"))
    module.add(SAddU32(dst=sgpr(srdSgpr), src0=sgpr("SrdD+0"), src1=sgpr(offSgpr), comment="fused-RS: slot SRD (lo)"))
    module.add(SAddCU32(dst=sgpr(srdSgpr + 1), src0=sgpr("SrdD+1"), src1=sgpr(offSgpr + 1), comment="fused-RS: slot SRD (hi)"))
    for elementIdx in range(nElements):
      addrCalc = self.ss.elementAddr[elementIdx]
      if self.ss.optSrdIncForRow and addrCalc.rowInc:
        module.add(addrCalc.incrementToNextRow(self.kernel, "D", self.ss, self.tmpS01, dst=srdSgpr))
      module.add(kw.chooseGlobalRead(True, bps, self.ss.elementDataRecv[elementIdx],
                                     vgpr(addrCalc.addrDVgpr), sgpr(srdSgpr, 4), soffset=0,
                                     offset=addrCalc.globalOffset, comment="fused-RS RECV: load slot src"))
    for elementIdx in range(nElements):
      module.add(SWaitCnt(vlcnt=nElements - 1 - elementIdx, comment="fused-RS: element %u of slot src" % elementIdx))
      for vi in range(self.gwvw):
        sumIdx = self.ss.elementSumIdx[elementIdx] + vi - kw.states.c.startVgprValu
        module.add(VCvtBF16toFP32(dst=vgpr(self.tmpVgpr), src=vgpr(self.ss.elementDataRecv[elementIdx] + vi // 2),
                                  vgprMask=None, vi=vi))
        module.add(VAddF32(dst=vgpr("ValuC+%u" % sumIdx), src0=vgpr(self.tmpVgpr), src1=vgpr("ValuC+%u" % sumIdx),
                           comment="fused-RS: += slot src"))
    module.add(nextLabel)
    module.add(SAddU32(dst=sgpr(srcSgpr), src0=sgpr(srcSgpr), src1=1, comment="fused-RS: next src"))
    module.add(SCmpLtU32(src0=sgpr(srcSgpr), src1=sgpr(rankW + 1), comment="fused-RS: src < W?"))
    module.add(SCBranchSCC1(labelName=loopLabel.getLabelName(), comment="fused-RS: next source"))
    kw.sgprPool.checkIn(srdSgpr)
    kw.sgprPool.checkIn(offSgpr)
    kw.sgprPool.checkIn(srcSgpr)

  def _emitFusedRSHandshake(self, module: Module):
    """Emit the FusedA2A=GemmRS handshake of the store pass being emitted.

    PUSH: per-band election, the band's SDMA COPY to FusedRSDst, the queue-tail ATOMICs after this
    card's last COPY to it, then a branch to the RECV pass's counter3 tally.
    RECV: the counter3 tally (kw.states.fusedRSTallyLabel) and, for the last WG, DRAIN.
    """
    kw = self.parentWriter
    mode = kw.states.fusedA2ADispatchMode
    assert mode in ("PUSH", "RECV"), mode
    tallyLabel = kw.states.fusedRSTallyLabel
    assert tallyLabel is not None, "the RECV pass already placed the counter3 tally"
    afterLabel = Label(kw.labels.getNameInc("fusedRS_handshake_after"), "")
    module.addComment2("fused-RS %s handshake" % mode)
    module.add(self.getEdgeMovInstType()(EXEC(), -1, "fused-RS: full exec before wave-0 election"))
    if mode == "PUSH":
      module.add(SWaitCnt(vscnt=0, comment="fused-RS: this wave's D stores are done"))
      module.add(SBarrier(comment="fused-RS SDMA handshake sync: every wave's D stores are done"))
      self._emitFusedA2AWave0Election(module, afterLabel.getLabelName())
      self._emitFusedRSPush(module)
      module.add(SBranch(labelName=tallyLabel.getLabelName(), comment="fused-RS: counter3 tally in the RECV pass"))
    else:
      self._emitFusedA2AWave0Election(module, afterLabel.getLabelName())
      module.add(tallyLabel)
      kw.states.fusedRSTallyLabel = None
      self._emitFusedA2ACounter3Tally(module, afterLabel.getLabelName())
      self._emitFusedRSDrain(module)
    module.add(afterLabel)
    module.add(self.getEdgeMovInstType()(EXEC(), -1, "fused-RS: restore full exec after the handshake"))

  def _emitFusedRSPush(self, module: Module):
    """PUSH-pass body, run by lane 0 of wave 0: counter1[band] elects the band's last WG, which submits
    the COPY; counter2[FusedRSDst] elects the last COPY submitter, which puts the queue-tail ATOMICs."""
    kw = self.parentWriter
    layout = fusedA2AKernArgLayout()
    fusedBase = kw.states.fusedA2AKernArgBase
    mt0, mt1 = self.kernel["MacroTile0"], self.kernel["MacroTile1"]
    ck = self.kernel["ClusterDim"][1]
    notLastLabel = Label(kw.labels.getNameInc("fusedRS_push_notlast"), "")

    myRankSgpr = kw.sgprPool.checkOut(1, tag="fusedRS_myRank", preventOverflow=False)
    targetSgpr = kw.sgprPool.checkOut(1, tag="fusedRS_target", preventOverflow=False)
    counterSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedRS_counter1Ptr", preventOverflow=False)
    tmpSgpr = kw.sgprPool.checkOut(2, tag="fusedRS_tmp", preventOverflow=False)
    module.add(kw.argLoader.loadKernArg(myRankSgpr, "KernArgAddress",
      sgprOffset=hex(fusedBase + layout["FusedMyRank"]), dword=1))
    module.add(SLShiftRightB32(dst=sgpr(targetSgpr), shiftHex=int(log2(mt0)), src=sgpr("SizesFree+0"),
                               comment="fused-RS: M-tiles = M >> log2(MT0=%u)" % mt0))
    if ck > 1:
      module.add(SLShiftLeftB32(dst=sgpr(targetSgpr), shiftHex=int(log2(ck)), src=sgpr(targetSgpr),
                                comment="fused-RS: WGs per band = M-tiles * Ck=%u" % ck))
    module.add(SSubU32(dst=sgpr(targetSgpr), src0=sgpr(targetSgpr), src1=1,
                       comment="fused-RS: counter1 wrap limit = WGs per band - 1"))
    bandSgpr = fusedRSBand(module, kw.sgprPool.checkOut(1, tag="fusedRS_band", preventOverflow=False)
                           if ck > 1 else None, ck)
    module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=sgpr(bandSgpr), shiftHex=2,
                              comment="fused-RS: counter1 index = band; * 4"))
    module.add(SAddU32(dst=sgpr(counterSgpr), src0=sgpr("FusedCounterPtr"), src1=sgpr(tmpSgpr),
                       comment="fused-RS: &counter1[band] lo"))
    module.add(SAddCU32(dst=sgpr(counterSgpr + 1), src0=sgpr("FusedCounterPtr+1"), src1=0,
                        comment="fused-RS: &counter1[band] hi"))
    module.add(SWaitCnt(kmcnt=0, comment="fused-RS: wait FusedMyRank"))
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=sgpr(targetSgpr), comment="fused-RS: SDATA in = wrap limit"))
    self._emitFusedA2ACounterInc(module, tmpSgpr, counterSgpr, FUSED_A2A_COUNTER1_OFFSET, "counter1",
                                 "fused-RS: old1 = atomic_inc(counter1[band])")
    module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=sgpr(targetSgpr),
                         comment="fused-RS: last WG of the band?"))
    module.add(SCBranchSCC0(labelName=notLastLabel.getLabelName(), comment="fused-RS: no -> no COPY"))
    kw.sgprPool.checkIn(counterSgpr)
    kw.sgprPool.checkIn(targetSgpr)

    flagBaseSgpr = kw.sgprPool.checkOutAligned(4, 4, tag="fusedRS_flagBase", preventOverflow=False)
    fusedA2ALoadFlagBaseByRank(module, self.parentWriter, flagBaseSgpr, "FusedRSDst", "FusedPeerGroupPtr")
    self._emitFusedA2ASdmaIssue(module, "FusedRSDst", myRankSgpr, "FusedNShard",
                                flagBaseSgpr, tmpSgpr, bandSgpr, mt1 * ck)
    if ck > 1:
      kw.sgprPool.checkIn(bandSgpr)

    self._emitFusedA2ACounter2Election(module, "FusedRSDst", tmpSgpr, notLastLabel.getLabelName())
    self._emitFusedA2AQueueTailAtomics(module, "FusedRSDst", myRankSgpr, flagBaseSgpr, tmpSgpr, peerFlag=False)
    module.add(notLastLabel)
    kw.sgprPool.checkIn(flagBaseSgpr)
    kw.sgprPool.checkIn(tmpSgpr)
    kw.sgprPool.checkIn(myRankSgpr)

  def _emitFusedA2ACounter3Tally(self, module: Module, notLastLabelName):
    """counter3 tally of every WG; all but the globally last branch to notLastLabelName."""
    kw = self.parentWriter
    c3Tmp = kw.sgprPool.checkOut(1, tag="fusedA2A_c3Tmp", preventOverflow=False)
    # S_ATOMIC_INC:  MEM[addr] = (tmp >= DATA) ? 0 : tmp + 1 ;  RETURN_DATA = tmp
    #
    # SDATA is both operands -- the wrap limit goes in, the pre-op value comes back
    # out of the same register.  A limit of FusedTotalWGs-1 makes the globally last
    # WG read back FusedTotalWGs-1 and leaves the counter at 0 behind it.
    #
    # On SMEM, GLC is also what makes an atomic return its pre-op value at all
    # (CDNA4 ISA Table 75); without it this is a fire-and-forget increment whose
    # "pre-op value" is whatever the register already held.
    #
    # SMEM ignores EXEC, so the wave-0 gate alone is what keeps this once per WG;
    # the gfx1250 VMEM atomic runs in lane 0 only.
    c3Limit = kw.sgprPool.checkOut(1, tag="fusedA2A_c3Limit", preventOverflow=False)
    module.add(SSubU32(dst=sgpr(c3Limit), src0=sgpr("FusedTotalWGs"), src1=1,
                       comment="wrap limit = FusedTotalWGs - 1 (what the last WG reads back)"))
    module.add(SMovB32(dst=sgpr(c3Tmp), src=sgpr(c3Limit),
                       comment="SDATA in = limit; the atomic overwrites it with the pre-op value"))
    self._emitFusedA2ACounterInc(module, c3Tmp, "FusedCounterPtr", FUSED_A2A_COUNTER3_OFFSET, "counter3",
                                 "old3 = atomic_inc(counter3), wrap at FusedTotalWGs-1, return pre-op")
    module.add(SCmpEQU32(src0=sgpr(c3Tmp), src1=sgpr(c3Limit),
                         comment="pre-op == FusedTotalWGs-1? (globally last WG)"))
    kw.sgprPool.checkIn(c3Limit)
    kw.sgprPool.checkIn(c3Tmp)
    module.add(SCBranchSCC0(labelName=notLastLabelName,
                            comment="not the last WG -> done (only the globally last WG drains)"))

  def _emitFusedRSDrain(self, module: Module):
    """DRAIN, run by lane 0 of the last WG to tally; skipped when W == 1.  Inbound, regardless of
    FusedDrain: wait until every other source's slot of this card's flag block reads
    (1 << segBands) - 1, then zero those slots.  Outbound, under DRAIN_SEND: wait until the outbound
    counter reads W - 1, then zero it.  The cursor region is cleared in every case."""
    kw = self.parentWriter
    assert self.wavelen == 32, "FusedA2A=GemmRS DRAIN builds a wave32 EXEC mask"
    layout = fusedA2AKernArgLayout()
    fusedBase = kw.states.fusedA2AKernArgBase
    skipLabel = Label(kw.labels.getNameInc("fusedRS_drain_skip"), "")
    pollLabel = Label(kw.labels.getNameInc("fusedRS_drain_poll"), "")
    module.addComment1("fused-RS DRAIN")

    rankWSgpr = kw.sgprPool.checkOutAligned(2, 2, tag="fusedRS_drainRankW", preventOverflow=False)
    wSgpr = rankWSgpr + 1
    drainSgpr = kw.sgprPool.checkOut(1, tag="fusedRS_drainFlag", preventOverflow=False)
    module.add(SLoadB64(dst=sgpr(rankWSgpr, 2), base=sgpr("KernArgAddress", 2),
                        soffset=hex(fusedBase + layout["FusedMyRank"]), comment="fused-RS: FusedMyRank, FusedW"))
    module.add(kw.argLoader.loadKernArg(drainSgpr, "KernArgAddress",
      sgprOffset=hex(fusedBase + layout["FusedDrain"]), dword=1))
    module.add(SWaitCnt(kmcnt=0, comment="fused-RS: wait FusedMyRank, FusedW, FusedDrain"))
    module.add(SCmpEQU32(src0=sgpr(wSgpr), src1=1, comment="fused-RS: W == 1?"))
    module.add(SCBranchSCC1(labelName=skipLabel.getLabelName(), comment="fused-RS: W == 1 -> nothing to drain"))

    flagBaseSgpr = kw.sgprPool.checkOutAligned(4, 4, tag="fusedRS_drainFlagBase", preventOverflow=False)
    tmpSgpr = kw.sgprPool.checkOut(2, tag="fusedRS_drainTmp", preventOverflow=False)
    fusedA2ALoadFlagBaseByRank(module, self.parentWriter, flagBaseSgpr, rankWSgpr, tmpSgpr)
    fusedRSOtherSourcesExec(module, tmpSgpr, rankWSgpr)
    want = tmpSgpr
    module.add(SSubU32(dst=sgpr(want), src0=32, src1=sgpr("FusedTokenTiles"), comment="fused-RS: 32 - segBands"))
    module.add(SLShiftRightB32(dst=sgpr(want), shiftHex=sgpr(want), src=-1,
                               comment="fused-RS: every band = (1 << segBands) - 1"))

    vOff = kw.vgprPool.checkOut(1, tag="fusedRS_drainPollOff")
    vVal = kw.vgprPool.checkOut(1, tag="fusedRS_drainPollVal")
    self._emitFusedA2ADrainRecv(module, flagBaseSgpr, sgpr(want), pollLabel, vOff, vVal)
    self._emitFusedA2ADrainSend(module, flagBaseSgpr, drainSgpr, drainSgpr, wSgpr, vOff, vVal, others=True)
    kw.vgprPool.checkIn(vVal)
    kw.vgprPool.checkIn(vOff)
    kw.sgprPool.checkIn(tmpSgpr)
    kw.sgprPool.checkIn(flagBaseSgpr)
    module.add(skipLabel)
    kw.sgprPool.checkIn(drainSgpr)
    kw.sgprPool.checkIn(rankWSgpr)
    SdmaRingEmitter.emitClearCursors(module, kw, "FusedCounterPtr", FUSED_A2A_CURSOR_BYTES)

  def _emitSubtileOobGuard(self, targetModule, blockIdxM: int, blockIdxN: int, labelPrefix: str = "subtile_skip_store"):
    """Emit M/N OOB guard branches for UseSubtileImpl NonEdge stores.

    Background
    ----------
    UseSubtileImpl assigns each wave a fixed subtile region of the output matrix.
    In the NonEdge path the macro-tile fits entirely within the output bounds, but
    individual wave groups within the macro-tile may still be out-of-bounds when
    the problem size is not a multiple of the macro-tile.  The SGPRs
    subtileM32ValidBlocksSgpr and subtileN16ValidBlocksSgpr count how many M/N
    blocks (in units of mBlockSize rows / nBlockSize columns) belong to valid
    output for this wave, and are set to None when no guard is needed (edge path
    or problem is tile-aligned).

    Logic
    -----
    For a store at (blockIdxM, blockIdxN):
      - If numValidNBlocks <= blockIdxN → N OOB: jump past ALL remaining stores.
        Valid because N is monotone: subsequent N groups (blockIdxN+1, ...) are also OOB.
      - If numValidMBlocks <= blockIdxM → M OOB: jump to the end of the current N group.
        Valid because M is monotone: remaining M elements in this N group are also OOB.

    The N guard is emitted ONCE per N group (when blockIdxN changes).  It branches to
    _subtileAllStoresEndLabel (past all stores).  _subtileNGroupSkipLabel marks the
    boundary between N groups; M guards branch there to skip the rest of the current
    N group without re-testing the remaining M elements.
    Both labels are placed by _finalizeSubtileOobGuards (called after the element loop).

    Returns a per-element skip Label only when there is no N guard (M-only case); the
    caller must add it after the store.  Returns None in all other cases.
    """
    # Full-tile guard elision: the PostLoopStoreInNll fused store is only reached
    # through the front guard (emitFusedStoreGuard), which already proved a full tile
    # (this workgroup covers a complete MacroTile: SizeI%MT0==0 && SizeJ%MT1==0 for its
    # tile). The OOB quick-exit compare+branch pairs below only ever fire when a wave-group
    # inside the MacroTile is out-of-bounds, which cannot happen under a full tile ->
    # they are provably dead. When skipping (skipOob), we still run all the N-group label /
    # deferred-SrdD-increment bookkeeping (so D addressing is byte-identical) and only elide
    # the s_cmpk_gt_u32 + s_cbranch instructions. The align8 exec masks are dead for the
    # same reason and are elided at their own emit sites (see _fusedFullTileNoGuards).
    skipOob = self._fusedFullTileNoGuards()
    guardMSgpr = self.parentWriter.states.subtileM32ValidBlocksSgpr
    guardNSgpr = self.parentWriter.states.subtileN16ValidBlocksSgpr
    # No guard SGPRs means the store is always in-bounds for this path; nothing to emit.
    # Under skipOob the guard SGPRs are deliberately NOT computed (they would be dead),
    # so they read back as None here -- but the N-group bookkeeping below must still run,
    # hence skipOob suppresses this early-out.
    if guardMSgpr is None and guardNSgpr is None and not skipOob:
      return None

    # --- N-group guard (emitted once per unique blockIdxN) ---
    # Branches to _subtileAllStoresEndLabel when N OOB, skipping all remaining stores.
    # Because N is monotone (blockIdxN increases each group), if this group is OOB
    # then every subsequent group is also OOB — no need to test them.
    if (guardNSgpr is not None or skipOob) and blockIdxN != self._subtilePrevBlockIdxN:
      # Place the previous N group's end label before starting a new group.
      if self._subtileNGroupSkipLabel is not None:
        targetModule.add(self._subtileNGroupSkipLabel)
        self._subtileNGroupSkipLabel = None
      self._emitOrDeferSrdDInc(targetModule)
      # Create the single end-of-all-stores label on the first N group.
      if self._subtileAllStoresEndLabel is None:
        endLabelName = self.parentWriter.labels.getNameInc("subtile_all_stores_end")
        self._subtileAllStoresEndLabel = Label(endLabelName, "end of all subtile NonEdge D stores")
      nGroupEndLabelName = self.parentWriter.labels.getNameInc(
        f"{labelPrefix}_N{blockIdxN}_end")
      nGroupEndLabel = Label(nGroupEndLabelName,
                             f"end of N group blockIdxN={blockIdxN} (M cbranch target)")
      nGuardCmp = blockIdxN * 16 if self.parentWriter.states.storeAlign8 else blockIdxN
      if not skipOob:
        targetModule.add(_scmpGtU32(self.parentWriter, sgpr("SubtileNGuard"), nGuardCmp,
                                     comment=f"quick-exit: clamped > {nGuardCmp}? (OOB -> skip all stores)"))
        targetModule.add(SCBranchSCC0(labelName=self._subtileAllStoresEndLabel.getLabelName(),
                                       comment=f"quick-exit: N OOB at blockIdxN={blockIdxN}, skip all remaining stores"))
      self._subtileNGroupSkipLabel = nGroupEndLabel
      self._subtilePrevBlockIdxN = blockIdxN

    # --- M guard (emitted per element) ---
    # Branches to end of current N group when M OOB, skipping remaining M elements.
    # Because M is monotone (blockIdxM increases within the N group), if this element
    # is OOB then all subsequent M elements in this N group are also OOB.
    # Full tile: the per-element M OOB branch is provably never taken (see top).
    # N-group bookkeeping above already ran, so deferred SrdD increments still land.
    if skipOob:
      return None
    if guardMSgpr is None:
      return None
    targetModule.add(_scmpGtU32(self.parentWriter, sgpr("SubtileMGuard"), blockIdxM,
                                 comment=f"quick-exit: numValidMBlocks > {blockIdxM}? (OOB -> skip N group)"))
    if guardNSgpr is not None and self._subtileNGroupSkipLabel is not None:
      # M OOB → jump to end of this N group (no per-element label needed).
      targetModule.add(SCBranchSCC0(labelName=self._subtileNGroupSkipLabel.getLabelName(),
                                     comment=f"quick-exit: M OOB at blockIdxM={blockIdxM}, skip rest of N group"))
      return None
    else:
      # No N guard → fall back to a per-element skip label (caller places it after the store).
      skipLabelName = self.parentWriter.labels.getNameInc(
        f"{labelPrefix}_M{blockIdxM}_N{blockIdxN}")
      skipLabel = Label(skipLabelName,
                        f"skip OOB store blockIdxM={blockIdxM} blockIdxN={blockIdxN}")
      targetModule.add(SCBranchSCC0(labelName=skipLabel.getLabelName(),
                                     comment=f"quick-exit: M OOB at blockIdxM={blockIdxM}, skip store"))
      return skipLabel

  def _finalizeSubtileOobGuards(self, targetModule, interleavedStoreWaits):
    """Place the pending N-group end label and end-of-all-stores label after the element loop.

    Must be called once after all elements have been emitted to close out the last
    N group and anchor the N-cbranch target past all stores.
    """
    # Staggered store: the deferred buffer_store is carried ACROSS write batches (a pair is
    # often its own batch), so it is drained only when the LAST batch closes. The store
    # (and any SrdD row advance held behind it) goes out before this batch's labels.
    _lastBatch = self.batchIdx >= self.numBatches - 1
    if _lastBatch:
      if self._pendingPhase2b is not None:
        targetModule.add(self._commitPendingPhase2b())
      assert self._pendingPhase2b is None and not self._deferredSrdDIncs(), \
        "staggered store: undrained Phase2b / SrdD increment at the end of the store"
    # Staged store cacheline align: a held pair whose line partner never arrived is stored as is.
    if (getattr(self.parentWriter.states, "subtileStagedHold", None) is not None
        and self.batchIdx >= self.numBatches - 1):
      targetModule.add(self._flushStagedHold())
    waitForC = (self._subtileAllStoresEndLabel is not None and interleavedStoreWaits
                and self.loadsBetaIssued > 0 and not self.tdmStoreLoadC
                and not self._fusedFullTileNoGuards())
    if waitForC:
      # The N exit and the final N group's M exit can skip C-load waits.
      # Normal completion and the M exit both advance SrdD if needed.
      if self._subtilePendingSrdDInc is not None and self._pendingPhase2b is None:
        targetModule.add(deepcopy(self._subtilePendingSrdDInc))
      done = Label(self.parentWriter.labels.getNameInc("subtile_c_loads_done"),
                   "subtile store batch complete")
      targetModule.add(SBranch(labelName=done.getLabelName(),
                               comment="normal stores already waited for C loads"))
    if self._subtileNGroupSkipLabel is not None:
      targetModule.add(self._subtileNGroupSkipLabel)
      self._subtileNGroupSkipLabel = None
    self._emitOrDeferSrdDInc(targetModule)
    if self._subtileAllStoresEndLabel is not None:
      targetModule.add(self._subtileAllStoresEndLabel)
      self._subtileAllStoresEndLabel = None
    if waitForC:
      targetModule.add(SWaitCnt(vlcnt=0, comment="drain C loads skipped by subtile store guards"))
      targetModule.add(done)

  def _emitAlign8ExecMask(self, module, tmpS, tmpS2, blockIdxM, blockIdxN, mGuardOffset, rowScaleShift):
    """Emit exec mask for partial M/N blocks in the NonEdge store path.

    Computes a 64-bit exec mask that disables OOB lanes for partial M and N
    blocks at the tile boundary.  The mask is the AND of an M component and
    an N component, each computed independently.

    MMA output layout (MI16x16, wavefront=64):
      64 lanes = 4 lane-groups (LGs) of 16 lanes each.
      Each LG owns consecutive M-rows:
        - Paired bf16 store: 8 M-rows per LG (32 rows total, 2 MMA tiles)
        - Scalar/fp32 store: 4 M-rows per LG (16 rows total, 1 MMA tile)
      Within each LG, lane_id % 16 selects the N-column (0..15).

    M mask algorithm:
      Given validRows (number of valid M-rows in this block), the number of
      active lane-groups is validRows / rowsPerLG.  Each LG occupies 16
      consecutive lanes, so the mask is the bottom (numValidLGs * 16) bits of
      a 64-bit word.  This is computed as:
        shiftAmt = 64 - validRows * (16 / rowsPerLG)
        mask = (uint64_t)-1 >> shiftAmt
      validM_wave is precomputed once per tile in _emitSubtileGuards.

    N mask algorithm:
      SubtileNGuard holds the clamped valid-N-column count for this wave.
      partialN = SubtileNGuard % 16 gives the number of valid columns within
      the last 16-column MMA tile.  The N mask disables columns >= partialN:
        nMask = (1 << partialN) - 1        e.g. partialN=5 -> 0x001F
        nMask = nMask | (nMask << 16)      replicate across both LG halves
      This 32-bit word is ANDed into both lo and hi halves of the exec mask.

    This sequence is designed to fit within the ds_bpermute latency window
    (~88 cycles at 4 cyc/issue) for zero-overhead execution on interior blocks.

    Args:
        module:         Target module to emit instructions into.
        tmpS:           SGPR index for mask result (2 consecutive, even-aligned).
        tmpS2:          SGPR index for scratch (2 consecutive).
        blockIdxM:      M block index for this store element.
        blockIdxN:      N block index for this store element.
        mGuardOffset:   Number of MMA tiles this store spans (2=paired, 1=single).
        rowScaleShift:  Left-shift to convert validRows to lane-count
                        (1 for paired/8-rows-per-LG, 2 for scalar-fp32/4-rows-per-LG).
    """
    miM = self.kernel["MatrixInstM"]
    blockStartRow = blockIdxM * miM
    validMWaveSgpr = self.parentWriter.states.subtileTotalMOffsetSgpr
    mMaskDone = Label(self.parentWriter.labels.getNameInc("align8_m_done"), "")

    # --- M mask: per-lane-group selection via right-shift ---
    isWave32 = self.wavelen == 32
    if isWave32:
      module.add(SMovB32(dst=sgpr(tmpS), src=-1, comment="mask = full"))
    else:
      module.add(SMovB64(dst=sgpr(tmpS, 2), src=-1, comment="mask = full"))
    module.add(_scmpGtU32(self.parentWriter, sgpr("SubtileMGuard"), blockIdxM + mGuardOffset,
                          comment=f"SubtileMGuard > {blockIdxM + mGuardOffset}? (block fully interior)"))
    module.add(SCBranchSCC1(labelName=mMaskDone.getLabelName(),
                            comment="interior M block -> mask stays -1"))
    if blockStartRow > 0:
      module.add(SSubU32(dst=sgpr(tmpS2), src0=sgpr(validMWaveSgpr), src1=blockStartRow,
                         comment=f"validRows = validM_wave - {blockStartRow}"))
      module.add(SCSelectB32(dst=sgpr(tmpS2), src0=0, src1=sgpr(tmpS2), comment="clamp to 0"))
      module.add(SLShiftLeftB32(dst=sgpr(tmpS2), src=sgpr(tmpS2), shiftHex=rowScaleShift,
                                comment=f"validRows * {1 << rowScaleShift}"))
    else:
      module.add(SLShiftLeftB32(dst=sgpr(tmpS2), src=sgpr(validMWaveSgpr), shiftHex=rowScaleShift,
                                comment=f"validM_wave * {1 << rowScaleShift}"))
    module.add(SSubU32(dst=sgpr(tmpS2), src0=self.wavelen, src1=sgpr(tmpS2),
                       comment=f"shiftAmt = {self.wavelen} - validRows * scale"))
    if isWave32:
      module.add(SLShiftRightB32(dst=sgpr(tmpS), src=-1, shiftHex=sgpr(tmpS2),
                                 comment="M mask = -1 >> shiftAmt"))
    else:
      module.add(SLShiftRightB64(dst=sgpr(tmpS, 2), src=-1, shiftHex=sgpr(tmpS2),
                                 comment="M mask = -1 >> shiftAmt"))
    # NOTE on fully-OOB blocks (validRows==0 => shiftAmt==wavelen): s_lshr masks the
    # shift count to log2(wavelen) bits, so -1 >> wavelen wraps to -1 >> 0 == -1 (a
    # FULL mask) instead of 0. That wrap is harmless here because every caller of this
    # helper still emits the per-store OOB skip branches, which jump over fully-OOB
    # blocks entirely -> the mask value is dead for them. The only caller that elided
    # those branches was the fused store, which now emits no mask at all (full-tile
    # only, see _fusedFullTileNoGuards), so no clamp is needed.
    # The subtile C load caller (_maskSubtileCLoad) does not keep those branches; it
    # relies on the SrdC gating (num_records 0) for fully-OOB blocks instead.
    module.add(mMaskDone)

    # --- N mask: per-column bit-mask for a partial N block ---
    # partialN = SubtileNGuard % 16: the number of valid columns this wave owns within
    # this 16-col MMA tile. A fully-OOB N block aliases onto "full" here (partialN==0),
    # which is safe because every caller but _maskSubtileCLoad keeps the per-store OOB skip
    # branches and so never reaches the store for such a block -- see the M-mask note above.
    # _maskSubtileCLoad relies on the SrdC gating instead of those branches.
    nCmpVal = (blockIdxN + 1) * 16
    nMaskDone = Label(self.parentWriter.labels.getNameInc("align8_n_done"), "")
    module.add(_scmpGtU32(self.parentWriter, sgpr("SubtileNGuard"), nCmpVal,
                          comment=f"clamped > {nCmpVal}? (interior: all 16 cols valid)"))
    module.add(SCBranchSCC1(labelName=nMaskDone.getLabelName(),
                            comment="interior N block -> mask unchanged"))
    module.add(SAndB32(dst=sgpr(tmpS2), src0=sgpr("SubtileNGuard"), src1=0xF,
                       comment="partialN = clamped %% 16, SCC=1 if non-zero"))
    nFullLabel = Label(self.parentWriter.labels.getNameInc("align8_n_full"), "")
    module.add(SCBranchSCC0(labelName=nFullLabel.getLabelName(),
                            comment="partialN==0 -> full 16-col block"))
    module.add(SLShiftLeftB32(dst=sgpr(tmpS2), src=1, shiftHex=sgpr(tmpS2),
                              comment="1 << partialN"))
    module.add(SSubU32(dst=sgpr(tmpS2), src0=sgpr(tmpS2), src1=1,
                       comment="(1 << partialN) - 1"))
    if isWave32:
      # wave32: replicate lo16 to both halves without extra scratch SGPR
      module.add(SMulI32(dst=sgpr(tmpS2), src0=sgpr(tmpS2), src1=hex(0x10001),
                         comment="replicate lo16 to both halves"))
      module.add(SAndB32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=sgpr(tmpS2),
                         comment="mask &= N mask"))
    else:
      module.add(SLShiftLeftB32(dst=sgpr(tmpS2+1), src=sgpr(tmpS2), shiftHex=16,
                                comment="replicate to hi16"))
      module.add(SOrB32(dst=sgpr(tmpS2), src0=sgpr(tmpS2), src1=sgpr(tmpS2+1),
                        comment="N mask word = lo16 | hi16"))
      module.add(SAndB32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=sgpr(tmpS2),
                         comment="mask_lo &= N mask"))
      module.add(SAndB32(dst=sgpr(tmpS+1), src0=sgpr(tmpS+1), src1=sgpr(tmpS2),
                         comment="mask_hi &= N mask"))
    module.add(nFullLabel)
    module.add(nMaskDone)

  def _weaveCapturePair(self, pairIdx):
    capture = self.parentWriter.states.subtileWeaveCaptureCurrent
    if capture is None:
      return None
    pairs = capture["pairs"]
    while len(pairs) <= pairIdx:
      pairs.append({"reads": [], "gap": None, "gapAnchor": None})
    return pairs[pairIdx]

  def _epilogueStagingReg(self, elementIdx: int, vi: int = 0, rIdx: int = 0) -> int:
    """Single source of truth for element `elementIdx`'s ValuC-relative STAGING
    register -- the VGPR that `v_accvgpr_read` copies the accumulator into and that
    the element's convert/pack then reads back. Both the up-front per-batch
    accvgpr_read block (AccVgpr read section) and the weave per-pair pop
    (_popSubtileAccVgprReads) derive their dest from here, so exactly ONE place maps
    (element -> staging register).

    This is the hard-coded elementSumIdx expression (the register checked out
    by AsmStoreState.setupStoreElementsForBatch via vgprPool.checkOutAligned). That
    direct, pool-order-dependent reference is what makes a dead-ValuC pack lease
    unsafe across the two-pass re-emit: reserving a ValuC slot in pass 2 perturbs the
    first-fit checkout so the staging layout shifts out from under a lease computed on
    pass 1 (see 2026-11-12 findings). This accessor is the chokepoint the epilogue
    register pool will acquire from in a single emission, so lease and staging agree
    on register identity by construction."""
    regsPerScalar = self.parentWriter.states.bpeCinternal // self.parentWriter.states.bpr
    return self.ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi + rIdx \
           - self.parentWriter.states.c.startVgprValu

  def _popSubtileAccVgprReads(self, elementIdx: int) -> Module:
    """PostLoopStoreInNll weave (4d-3b): pop ONE element's accvgpr_read items.

    In weave mode the up-front per-batch accvgpr_read block (see the AccVgpr read
    section) is skipped so it does not force every terminal MFMA to retire before
    any store work. Instead each element's reads are popped here, at its paired-
    store site, into that pair's Phase1 — in the SAME queue order and with the SAME
    ValuC (holder) routing as the up-front block, so the AGPR->ValuC mapping stays
    byte-identical. Elements MUST be popped in ascending elementIdx order across the
    batch (partner/sba=0 before current/sba=1) to preserve that queue order.
    """
    module = Module(f"weaveAccVgprRead_elt{elementIdx}")
    regsPerScalar = self.parentWriter.states.bpeCinternal // self.parentWriter.states.bpr
    for vi in range(self.gwvw):
      for rIdx in range(0, regsPerScalar):
        dstIdx = self._epilogueStagingReg(elementIdx, vi, rIdx)
        readInst = replaceHolder(self.codeAccVgprRead.popFirstItem(), dstIdx)
        pairCapture = self._weaveCapturePair(
          self.parentWriter.states.subtileWeavePairCounter)
        if pairCapture is not None:
          srcs = getattr(readInst, "srcs", None)
          pairCapture["reads"].append((readInst, srcs[0] if srcs else None))
        module.add(readInst)
    return module

  def _weaveReadForEpilogue(self, module, elementIdx: int):
    """Weave + ValuC-rewriting epilogue: pop this element's accvgpr_read BEFORE the
    epilogue (bias/SAV/scaleAB/activation/alpha) rewrites ValuC. The paired store
    site (which normally pops the pair's reads into Phase1) skips its own pop when
    self._weaveReadBeforeEpilogue is set.

    Readiness (a pair's terminal MFMAs must be issued before its accvgpr_read) is
    emitted once per pair, at the sba=0 (even tt0) element. Reads are still popped
    in ascending elementIdx order (the codeAccVgprRead queue order), preserved here
    because the caller invokes this in element-loop order. Orphan elements (no
    partner in this batch, only outside the front-guarded full-tile weave path)
    fall back to flushing all pending MFMA groups."""
    element = self.batchElements[elementIdx]
    tt0 = element[1]
    if tt0 % 2 == 0:
      partnerElementIdx = elementIdx + 1
      partnerExists = (partnerElementIdx < len(self.batchElements) and
                       self.batchElements[partnerElementIdx][1] == tt0 + 1)
      if partnerExists:
        # sba=0, first of pair: ensure this pair's terminal MFMAs are issued before
        # its reads (idempotent; a previous pair's lookahead usually issued them).
        self._weaveEmitReady(module, self.parentWriter.states.subtileWeavePairCounter)
      else:
        self._weaveEmitAll(module)  # orphan sba=0
    else:
      partnerElementIdx = elementIdx - 1
      partnerExists = (partnerElementIdx >= 0 and
                       self.batchElements[partnerElementIdx][1] == tt0 - 1)
      if not partnerExists:
        self._weaveEmitAll(module)  # orphan sba=1 (batch split)
      # paired sba=1: readiness already emitted at the sba=0 partner above.
    module.add(self._popSubtileAccVgprReads(elementIdx))

  def _weaveLookahead(self):
    """How many store-pairs ahead a pair's terminal MFMAs are pre-issued (the
    MFMA->accvgpr_read latency window; set alongside the extraction keepInLoop)."""
    return self.parentWriter.states.subtileWeaveLookahead

  def _weaveMfmaGroups(self):
    """Return the terminal-MFMA groups dict (pair -> [insts]) or None (no weave)."""
    if not self._weaveMode:
      return None
    return self.parentWriter.states.subtileWeaveMfmaGroups

  def _weaveEmitGroup(self, module, pair):
    """Emit the terminal MFMAs for store-pair `pair` once (idempotent)."""
    groups = self._weaveMfmaGroups()
    if groups is None or pair not in groups:
      return
    emitted = self.parentWriter.states.subtileWeaveEmitted
    if pair in emitted:
      return
    for inst in groups[pair]:
      module.add(inst)
    emitted.add(pair)

  def _weaveEmitReady(self, module, uptoPair):
    """Ensure every pair's terminal MFMAs up to and including `uptoPair` are emitted
    (readiness: a pair's final acc must be computed before its accvgpr_read)."""
    groups = self._weaveMfmaGroups()
    if groups is None:
      return
    for q in range(0, uptoPair + 1):
      self._weaveEmitGroup(module, q)

  def _weaveEmitAll(self, module):
    """Safety net: emit any still-pending terminal MFMAs (covers the orphan /
    batch-split store paths, where the per-pair acc//8 mapping does not apply).
    A no-op in the full-tile paired-only case that the front guard enforces."""
    groups = self._weaveMfmaGroups()
    if groups is None:
      return
    for q in sorted(groups.keys()):
      self._weaveEmitGroup(module, q)

  def _buildSubtileInteriorStores(self, forceSlc: bool = False) -> Module:
    """The guard-free interior store body, see _buildSubtileInteriorStoreBody.

    The store cacheline align pairs the two halves of the same 128B lines. When a wave is an odd
    number of half-lines tall (MIWaveTile[0] % 4 == 2), waves alternate between starting
    on a line and starting mid-line, so one fixed pairing is aligned in every other wave
    only. Emit the body once per alignment and let each wave pick its own at run time."""
    sel = self._cachelineAlignLineStartSelector() if self._plainCachelineAlignActive() else None
    if sel is None:
      return self._buildSubtileInteriorStoreBody(forceSlc, self._cachelineAlignLineStartParity())
    slot = self.parentWriter.states.subtilePairPackSlot
    body0 = self._buildSubtileInteriorStoreBody(forceSlc, 0)
    self.parentWriter.states.subtilePairPackSlot = slot   # both bodies leave the same state
    body1 = self._buildSubtileInteriorStoreBody(forceSlc, 1)
    mod = Module("subtileInteriorStoresPerWave")
    midLine = Label(self.parentWriter.labels.getNameInc("subtile_cacheline_align_midline"),
                    "this wave starts mid-line: lines start at odd pairs")
    done = Label(self.parentWriter.labels.getNameInc("subtile_cacheline_align_done"), "")
    if sel == "wave":
      sT = self._epilogScratchSgpr(1)
      mod.add(VReadfirstlaneB32(dst=sgpr(sT), src=vgpr("Serial"), comment="lane 0 serial of this wave"))
      mod.add(SBitcmp1B32(src0=sgpr(sT), src1=int(log2(self.kernel["WavefrontSize"])),
                          comment="SCC = wave position in M, bit 0"))
      self._epilogScratchFree(sT)
    else:
      mod.add(SBitcmp1B32(src0=sgpr("WorkGroup0"), src1=0, comment="SCC = tile position in M, bit 0"))
    mod.add(SCBranchSCC1(labelName=midLine.getLabelName(), comment="odd -> starts mid-line"))
    mod.add(body0)
    mod.add(SBranch(labelName=done.getLabelName(), comment="interior stores done"))
    mod.add(midLine)
    mod.add(body1)
    mod.add(done)
    return mod

  def _cachelineAlignLineStartSelector(self):
    """How a wave tells whether its first paired store starts a 128B line, or None when
    every wave does. A wave is MIWaveTile[0]/2 half-lines tall; if that is odd the wave's
    first half-line index is (WorkGroup0 * MIWaveGroup[0] + waveId0) mod 2:
      "wave": MIWaveGroup[0] even -> bit 0 of the wave's position in M (waveId0)
      "tile": MIWaveGroup[0] == 1 -> bit 0 of WorkGroup0."""
    miwt0 = self.kernel["MIWaveTile"][0]
    if miwt0 % 4 != 2 or miwt0 < 6:
      return None
    miwg0 = self.kernel["MIWaveGroup"][0]
    if miwg0 == 1:
      return "tile"
    if miwg0 % 2 == 0:
      return "wave"
    return None

  def _buildSubtileInteriorStoreBody(self, forceSlc: bool, cachelineAlignParity: int) -> Module:
    """Lever 1 (SubtileBf16EpilogueOpt Stage2) — guard-free/mask-free interior store body.

    Re-emits the 16bit subtile stores for the current batch WITHOUT `_emitSubtileOobGuard`
    (no `s_cmp`/`s_cbranch`) and WITHOUT the align8 exec mask (interior blocks yield mask
    -1), for selection at runtime when the whole wave-group is fully interior.  Mirrors the
    main store loop's control flow and its DEFERRED SrdD row-increment exactly:
      - `incrementToNextRow` is a pure function of `addrCalc.rowInc` (no state mutation) and
        the kernel is CompactLoopStore=False (legacy self-contained increments), so calling
        it again here is safe and produces an equivalent increment.
      - the pending inc is flushed at N-group transitions only when the N guard SGPR is set
        (matching `_emitSubtileOobGuard`), else once at the end (matching
        `_finalizeSubtileOobGuards`).
    Only called when guards are set (problem not tile-aligned) — otherwise the baseline
    body is already guard-free and no peel is emitted.
    """
    mod = Module("subtileInteriorStores")
    prefixOffset = self.parentWriter.states.c.startVgprValu
    optInc = self.ss.optSrdIncForRow
    nGuardSet = self.parentWriter.states.subtileN16ValidBlocksSgpr is not None
    pendingInc = None
    prevN = -1

    # SubtileBpermutePipelining (quest): depth-2 double-buffered transpose pipeline
    # for architectures that retain the LDS shuffle.
    #
    # The single-buffer path fully exposes each group's ds_bpermute LDS round-trip
    # (s_waitcnt lgkmcnt(0), ~50-70 cyc/group).  Here we rotate the 4-VGPR pack buffer
    # and the address scratch across 2 copies so that, in steady state, we ISSUE group
    # N+1 (pack + ds_bpermute) BEFORE we COMMIT group N (wait + permlane + store).
    # Group N's wait is then hidden behind N+1's issue, and the wait drains only to
    # dscnt=4 (N+1's four ds_bpermute still in flight) instead of 0.
    #
    # gfx950 permlane16 is synchronous VALU and has no LDS round trip to hide, so
    # emit its paired stores directly and avoid allocating the second pipeline
    # buffer.  Unsupported configurations keep the established pipeline.
    usePermlane16 = getattr(self, "_permlane16Active", False)
    pipePack1 = None
    pipeAddr1 = None
    if not usePermlane16:
      pipePack1 = self.parentWriter.vgprPool.checkOutAligned(4, 2, tag="subtilePipePack1")
      pipeAddr1 = self.parentWriter.vgprPool.checkOut(1, tag="subtilePipeAddr1")
      packBuf = [self.cvtVgprStruct.vgprBf16Temp, pipePack1]
      addrBuf = [self.cvtVgprStruct.vgprAddrScratch, pipeAddr1]
    pipeK = 0
    pending = None  # (packVgpr, addrVgpr, globalOffset, tt0) issued but not yet committed

    def commitPending(dscnt):
      nonlocal pending
      if pending is not None:
        mod.add(self._emitPairedStoreCommit(pending[0], pending[1], pending[2], pending[3], dscnt,
                                            pending[4], forceSlc=forceSlc))
        pending = None

    def issuePaired(pairAddrCalc, sumIdx0, sumIdx1, tt0, blockIdxN):
      nonlocal pipeK, pending
      if usePermlane16:
        mod.add(self._emit16bitSubtilePairedStore(
          pairAddrCalc, sumIdx0, sumIdx1, prefixOffset, tt0,
          blockIdxM=tt0, blockIdxN=blockIdxN, interior=True, forceSlc=forceSlc))
        return
      buf = pipeK % 2
      issueMod, globalOffset = self._emitPairedStoreIssue(packBuf[buf], addrBuf[buf],
                                                          pairAddrCalc, sumIdx0, sumIdx1, prefixOffset, tt0)
      mod.add(issueMod)
      # Commit the group issued on the previous iteration: its ds_bpermute overlapped
      # this issue.  Leave dscnt=4 (this group's four ds_bpermute) still in flight.
      commitPending(dscnt=4)
      pending = (packBuf[buf], addrBuf[buf], globalOffset, tt0, pairAddrCalc)
      pipeK += 1

    def flushAtTransition(blockIdxN):
      nonlocal pendingInc, prevN
      if nGuardSet and blockIdxN != prevN:
        # Drain the pipeline before the SRD row increment: deferred stores use the
        # current SrdD, so no store may cross the increment.
        commitPending(dscnt=0)
        if pendingInc is not None:
          mod.add(pendingInc)
          pendingInc = None
        prevN = blockIdxN

    plainCachelineAlign = usePermlane16 and self._plainCachelineAlignActive()
    alignedSecond = set()   # elementIdx of the sba=1 element of a pair already stored by a cacheline align
    bpeCurr = self.parentWriter.states.bpeCexternal
    bpeDest = self.parentWriter.states.bpeCexternalGSU1
    nE = len(self.batchElements)

    for elementIdx, element in enumerate(self.batchElements):
      tt0 = element[1]
      blockIdxN = element[0]
      addrCalc = self.ss.elementAddr[elementIdx]
      if tt0 % 2 == 1:
        # sba=1 element: emit the pair (or orphan) store.
        partnerElementIdx = elementIdx - 1
        partnerExists = (partnerElementIdx >= 0 and
                         self.batchElements[partnerElementIdx][1] == tt0 - 1)
        if partnerExists and elementIdx in alignedSecond:
          continue
        if partnerExists:
          flushAtTransition(blockIdxN)
          partnerAddrCalc = self.ss.elementAddr[partnerElementIdx]
          sumIdx0 = self.ss.elementSumIdx[partnerElementIdx]
          sumIdx1 = self.ss.elementSumIdx[elementIdx]
          # Store cacheline align with the next pair of this N-group when the two are the halves of
          # the same 128B lines (both in this batch, 64B apart).
          b0, b1 = elementIdx + 1, elementIdx + 2
          if (plainCachelineAlign and ((tt0 - 1) // 2) % 2 == cachelineAlignParity and b1 < nE
              and self.batchElements[b0][0] == blockIdxN and self.batchElements[b0][1] == tt0 + 1
              and self.batchElements[b1][0] == blockIdxN and self.batchElements[b1][1] == tt0 + 2
              and self.ss.elementAddr[b0].addrDVgpr == partnerAddrCalc.addrDVgpr
              and (self.ss.elementAddr[b0].globalOffset - partnerAddrCalc.globalOffset) * bpeDest // bpeCurr == 64):
            mod.add(self._emitPlainCachelineAlignPair(partnerAddrCalc, sumIdx0, sumIdx1,
                                            self.ss.elementAddr[b0], self.ss.elementSumIdx[b0],
                                            self.ss.elementSumIdx[b1], prefixOffset, tt0 - 1, blockIdxN, forceSlc))
            alignedSecond.add(b1)
            continue
          issuePaired(partnerAddrCalc, sumIdx0, sumIdx1, tt0 - 1, blockIdxN)
        else:
          flushAtTransition(blockIdxN)
          # Scalar store reuses buffer 0 (cvtVgprStruct scratch); drain the pipeline first.
          commitPending(dscnt=0)
          sumIdx0 = self.ss.elementSumIdx[elementIdx]
          mod.add(self._emit16bitSubtileScalarStore(addrCalc, sumIdx0, prefixOffset, tt0,
                    blockIdxM=tt0, blockIdxN=blockIdxN, interior=True, forceSlc=forceSlc))
      else:
        # sba=0 element: defer the SrdD row increment (as the guarded path does).
        # Under absolute addressing the cursor must not move at all: this path is
        # inside the same store as the guarded one, and a surviving advance here
        # would be added on top of the row each store already names in soffset.
        if optInc and addrCalc.rowInc and not self._subtileDeferRow(addrCalc):
          pendingInc = addrCalc.incrementToNextRow(self.kernel, "D", self.ss, self.tmpS01)
        partnerElementIdx = elementIdx + 1
        partnerExists = (partnerElementIdx < len(self.batchElements) and
                         self.batchElements[partnerElementIdx][1] == tt0 + 1)
        if not partnerExists:
          flushAtTransition(blockIdxN)
          commitPending(dscnt=0)
          sumIdx0 = self.ss.elementSumIdx[elementIdx]
          mod.add(self._emit16bitSubtileScalarStore(addrCalc, sumIdx0, prefixOffset, tt0,
                    blockIdxM=tt0, blockIdxN=blockIdxN, interior=True, forceSlc=forceSlc))
    # Drain the final pipelined group, then flush any deferred SRD increment.
    commitPending(dscnt=0)
    if pendingInc is not None:
      mod.add(pendingInc)

    if pipePack1 is not None:
      self.parentWriter.vgprPool.checkIn(pipePack1)
      self.parentWriter.vgprPool.checkIn(pipeAddr1)
    return mod

  def _emit16bitSubtilePairedStore(self, addrCalc, sumIdx0: int, sumIdx1: int, prefixOffset: int, tt0: int = 0, blockIdxM: int = 0, blockIdxN: int = 0, interior: bool = False, forceSlc: bool = False) -> Module:
    """Emit a paired 16bit store combining sba=0 and sba=1 subtile data.

    Works for both bf16 and fp16 HPA output types.

    sba = subtile block index along A (M dimension).  UseSubtileImpl iterates over
    two subtile groups (sba=0, sba=1) that share the same (tt1, tt0) element
    coordinates but draw from different accumulator registers.  The element list
    therefore contains consecutive pairs with identical (tt1, tt0): sba=0 first
    (even elementIdx), sba=1 second (odd elementIdx).

    Converts 8 f32 accvgprs (4 from sba=0, 4 from sba=1) to 16bit.  Eligible
    gfx950 wave64 MI16 stores use two v_permlane16_swap_b32 instructions; other
    configurations retain ds_bpermute + v_permlane32_swap_b32.  It then issues
    1 × buffer_store_dwordx4 at the sba=0 element's address.  The cvtVgpr block
    is 2-aligned (64-bit) in KWA so vgprBf16Temp satisfies the dwordx4 alignment.

    Args:
      addrCalc:     AddrCalculation for the sba=0 element.
      sumIdx0:      elementSumIdx for the sba=0 element.
      sumIdx1:      elementSumIdx for the sba=1 element.
      prefixOffset: parentWriter.states.c.startVgprValu (offset into ValuC).
      tt0:          thread-tile M index (same for both sba=0 and sba=1).
      forceSlc:     force the slc bit regardless of NonTemporalD.
    """
    module = Module("16bitSubtilePairedStore")
    # Composed from Phase1 (pack/address) + Phase2 (shuffle/store).  On the fallback
    # LDS path the split lets PLSIN interleave MFMAs across the ~88-cycle
    # ds_bpermute latency; the gfx950 permlane16 path has no lgkmcnt dependency.
    vPack = self._pairPackQuad()
    module.add(self._emit16bitSubtilePairedStorePhase1(
      addrCalc, sumIdx0, sumIdx1, prefixOffset, tt0=tt0, blockIdxM=blockIdxM, blockIdxN=blockIdxN,
      interior=interior, vPackOverride=vPack))
    module.add(self._emit16bitSubtilePairedStorePhase2(addrCalc, tt0=tt0, interior=interior,
                                                       forceSlc=forceSlc, vPackOverride=vPack))
    self._advancePairPackQuad()
    return module

  def _emit16bitSubtilePairedStoreWoven(self, addrCalc, sumIdx0: int, sumIdx1: int, prefixOffset: int, pairIdx: int, tt0: int = 0, blockIdxM: int = 0, blockIdxN: int = 0, forceSlc: bool = False) -> Module:
    """4d-3b weave variant of _emit16bitSubtilePairedStore: Phase1, then a gap
    that later receives terminal MFMAs, then Phase2.

    After the planner fills the gap, LogicalScheduler._interleaveStoreConvertIntoGapMfmas
    spreads Phase1's v_cvt_pk (2 VALU per MFMA) into that gap so the convert hides
    v_mfma_scale issue latency the same way ds_read does in the main loop. Phase2
    (permlane + buffer_store) stays after the convert has filled vPack.
    """
    module = Module("16bitSubtilePairedStoreWoven")
    staggered = self._staggerStoreActive() and pairIdx >= self._staggerStartPair()
    vPack = self._pairPackQuad(pairIdx)
    hoistVoff = staggered and self._cachelineAlignVoffHoistKey(addrCalc) is not None
    vAddrSlot = self.PLAIN_ADDR if hoistVoff else (self._pairAddrSlot(pairIdx) if staggered else None)
    phase1 = self._emit16bitSubtilePairedStorePhase1(
      addrCalc, sumIdx0, sumIdx1, prefixOffset, tt0=tt0, blockIdxM=blockIdxM, blockIdxN=blockIdxN,
      vPackOverride=vPack, vAddrScratchOverride=None if hoistVoff else vAddrSlot, skipAddr=hoistVoff)
    module.add(phase1)
    gap = Module(f"PlsinGap_pair{pairIdx}")
    self._weaveEmitGroup(gap, pairIdx + self._weaveLookahead())
    module.add(gap)
    pairCapture = self._weaveCapturePair(pairIdx)
    if pairCapture is not None:
      phase1Items = list(phase1.flatitems())
      pairCapture["gap"] = gap
      pairCapture["gapAnchor"] = phase1Items[-1] if phase1Items else None
    if staggered:
      # Phase2a: permlane only (no buffer_store). Keeps the name "16bitSubtilePairedStorePhase2"
      # so the convert-interleave still fires. The buffer_store is deferred to the next pair
      # (flushed by _commitPendingPhase2b at the call site) -- this is the one-iteration hold.
      module.add(self._emit16bitSubtilePairedStorePhase2(addrCalc, tt0=tt0, forceSlc=forceSlc,
                                                         vPackOverride=vPack, emitStore=False))
      self._pendingPhase2b = (addrCalc, tt0, forceSlc, vPack, vAddrSlot, pairIdx,
                              {"blockIdxN": blockIdxN, "aligned": False})
    else:
      module.add(self._emit16bitSubtilePairedStorePhase2(addrCalc, tt0=tt0, forceSlc=forceSlc,
                                                         vPackOverride=vPack))
    self._advancePairPackQuad()
    return module

  def _emit16bitSubtilePairedStorePhase1(self, addrCalc, sumIdx0: int, sumIdx1: int, prefixOffset: int, tt0: int = 0, blockIdxM: int = 0, blockIdxN: int = 0, interior: bool = False, vPackOverride=None, vAddrScratchOverride=None, skipAddr: bool = False) -> Module:
    """Phase 1 (issue) of the paired dwordx4 store — see _emit16bitSubtilePairedStore.

    Emits, with NO s_barrier and NO buffer_store:
      * 4x v_cvt_pk_*_f32  : pack 8 f32 accvgprs (sba=0 + sba=1) into vPack+0..+3
      * fallback only: 4x ds_bpermute_b32 to gather partner lane-group dwords
      * address compute    : adjusted D store address into vgprAddrScratch, plus the
                             (optional) align8 partial-block exec mask into tmpS01,
                             overlapped with the in-flight ds_bpermute

    The live state handed to Phase 2 is vPack+0..+3 (cvtVgprStruct.vgprBf16Temp,
    2-aligned), vgprAddrScratch and (align8) tmpS01/tmpS23.  Because MFMAs may run
    between the phases, this method must not clobber any register the MFMA schedule
    depends on (it only writes the shared cvtVgpr scratch block + tmp SGPRs).
    """
    module = Module("16bitSubtilePairedStorePhase1")
    isFp16 = self.kernel["ProblemType"]["DestDataType"].isHalf()

    # Reuse cvtVgprStruct.vgprBf16Temp..vgprBf16Inc (+0..+3) as 4 scratch vgprs.
    # The cvtVgpr block is allocated with 2-alignment (64-bit aligned) in KWA so that
    # vgprBf16Temp is at an even VGPR index, satisfying buffer_store_dwordx4's
    # alignment requirement.  The +0..+3 slots are safely overwritten here as pack/perm
    # staging for each pair.
    # The 128B-column merge needs both halves of a column live at once, so it packs
    # the offset-64 store into a second quad and computes its own Q/R addresses.
    vPack = self.cvtVgprStruct.vgprBf16Temp if vPackOverride is None else vPackOverride

    vPermAddr    = self.cvtVgprStruct.vgprPermAddr
    vLGDelta     = self.cvtVgprStruct.vgprLaneGroupDelta
    vAddrScratch = self.cvtVgprStruct.vgprAddrScratch if vAddrScratchOverride is None else vAddrScratchOverride
    addrDVgpr    = addrCalc.addrDVgpr

    typeStr = "fp16" if isFp16 else "bf16"
    VCvtPkF32to16 = VCvtPkF32toFP16 if isFp16 else VCvtPkF32toBF16
    module.addComment1(f"{typeStr} paired dwordx4 store tt0={tt0} (sba=0+sba=1): pack 8 f32 accvgprs -> 4 {typeStr} dwords")

    # Pack sba=0 subtile: ValuC+sumIdx0+{0,1} → vPack+0; ValuC+sumIdx0+{2,3} → vPack+1
    # Pack sba=1 subtile: ValuC+sumIdx1+{0,1} → vPack+2; ValuC+sumIdx1+{2,3} → vPack+3
    def vc(sumIdx, vi):
      idx = sumIdx + vi - prefixOffset
      return vgpr("ValuC+" + str(idx))

    def packF32pair(dst, src0, src1, comment):
      """Pack two f32 VGPRs into one dword of two 16bit values."""
      module.add(VCvtPkF32to16(dst=dst, src0=src0, src1=src1, comment=f"{comment} -> {typeStr}"))

    packF32pair(self._vPackReg(vPack, 0), vc(sumIdx0, 0), vc(sumIdx0, 1), f"sba=0 tt0={tt0}[0:1]")
    packF32pair(self._vPackReg(vPack, 1), vc(sumIdx0, 2), vc(sumIdx0, 3), f"sba=0 tt0={tt0}[2:3]")
    packF32pair(self._vPackReg(vPack, 2), vc(sumIdx1, 0), vc(sumIdx1, 1), f"sba=1 tt0={tt0}[0:1]")
    packF32pair(self._vPackReg(vPack, 3), vc(sumIdx1, 2), vc(sumIdx1, 3), f"sba=1 tt0={tt0}[2:3]")

    # Compute the adjusted D address into vgprAddrScratch (overlapping the
    # ds_bpermute on the fallback path).  addrDVgpr holds the M-byte offset
    # in bpeCexternal units; scale to bpeCexternalGSU1 (16bit=2 bytes) then add
    # lane_group*8 so the dwordx4 store lands at the correct row.  addrDVgpr and
    # vgprPermAddr are left unchanged — vgprAddrScratch is dedicated scratch.
    bpeCurr = self.parentWriter.states.bpeCexternal
    bpeDest = self.parentWriter.states.bpeCexternalGSU1
    addrScaleShift = int(log2(bpeCurr // bpeDest)) if bpeCurr > bpeDest else 0
    # The align8 exec mask only narrows the buffer_store_dwordx4 below (it is applied in
    # Phase2, AFTER either shuffle, so it plays no part in the lane assembly).
    # In the full-tile fused store every block is fully interior -> the mask is all-ones,
    # so both the compute here and the apply/restore in Phase2 are elided. The interior
    # peel body reaches the same conclusion per-block via `interior`. Phase2 uses the SAME
    # predicate, so the tmpS01 producer/consumer pair stays in sync. Elsewhere the
    # mask-compute branches are self-contained within Phase1 and do not interfere with
    # MFMAs interleaved between Phase1 and Phase2.
    useAlign8 = (self.parentWriter.states.storeAlign8 and not interior
                 and not self._fusedFullTileNoGuards())

    # The permlane16 shuffle assembles the eight rows with two
    # v_permlane16_swap instructions in Phase2 and needs no LDS round-trip.
    # The align8 mask is computed from output geometry and applied after the
    # shuffle, so guarded partial paired stores use the same mask machinery.
    if not getattr(self, "_permlane16Active", False):
      module.addComment1("ds_bpermute in-place: gather packed dwords from partner lane-group")
      for k in range(4):
        module.add(DSBPermuteB32(dst=self._vPackReg(vPack, k), src0=vgpr(vPermAddr), src1=self._vPackReg(vPack, k),
                                 comment=f"perm dword {k}"))

    # The ds_bpermute has ~88 cycles of LDS latency.  Overlap SALU/VALU work here:
    #   1. Compute the adjusted D store address (VALU).
    #   2. Compute the exec mask for partial M/N blocks (SALU) — suppresses OOB lanes
    #      at tile boundaries without adding latency to the critical path.
    # The hoisted address is identical for every paired store sharing this
    # addrDVgpr and N-group -- the per-M-subtile-pair stride rides the MUBUF
    # immediate offset in Phase2, not addrDVgpr -- so it is computed once and
    # recomputed only when either changes. Safe only on the full-tile fused
    # arm, where every paired store is straight-line and unconditional; a
    # guarded path can branch past the producer, so it keeps the per-store
    # recompute.
    # Under permlane16 the row-byte delta is (lane_group&1)*12 rows,
    # precomputed into the (otherwise-dead) vPermAddr slot; otherwise it is the
    # standard lane_group*8 in vLGDelta.
    vRowDelta = vPermAddr if self._permlane16Active else vLGDelta
    deltaStr = "(lane_group&1)*12rows" if self._permlane16Active else "lane_group*8"
    hoistAddr = self._fusedFullTileNoGuards()
    # optSingleColVgpr materializes addrDVgpr once for the whole store and
    # optSrdIncForRow advances rows/N groups through SrdD, so the base is invariant
    # across N groups too and blockIdxN drops out of the key.  Without both, an N
    # group may rewrite addrDVgpr in place and the base has to be recomputed.
    # singleColDAddrUpdated only exists on the optSingleColVgpr branch of StoreState.
    nGroupInvariant = bool(self.ss.optSingleColVgpr and self.ss.optSrdIncForRow
                           and getattr(self.ss, "singleColDAddrUpdated", False))
    addrAlreadyLive = (hoistAddr
                       and vAddrScratchOverride is None   # staggered stores rotate addr slots:
                                                          # each pair must recompute into its own
                                                          # slot (byte-neutral), never reuse a
                                                          # hoisted base that lives in a different slot
                       and (self.parentWriter.states.subtileHoistedAddrArm
                            == self.parentWriter.states.subtileStoreArmId)
                       and self.parentWriter.states.subtileHoistedAddrDVgpr == addrDVgpr
                       and (nGroupInvariant
                            or self.parentWriter.states.subtileHoistedAddrBlockN == blockIdxN))
    if skipAddr:
      # Woven cacheline align with hoisted voffsets: the store address does not depend on the pair
      # (the pair's M offset rides the MUBUF immediate), so nothing is computed per pair.
      module.addComment1("store address hoisted (woven cacheline align): no per-pair address")
    elif addrAlreadyLive:
      module.addComment1(f"reuse hoisted dwordx4 base in v{vAddrScratch} (addrDVgpr={addrDVgpr}, N={blockIdxN})")
    elif addrScaleShift:
      module.add(VLShiftRightB32(dst=vgpr(vAddrScratch), shiftHex=addrScaleShift,
                                 src=vgpr(addrDVgpr), comment=f"scale addrDVgpr bpe {bpeCurr}->{bpeDest}"))
      module.add(VAddU32(dst=vgpr(vAddrScratch), src0=vgpr(vAddrScratch), src1=vgpr(vRowDelta),
                         comment=f"adjusted D addr = scaled addrDVgpr + {deltaStr}"))
    else:
      module.add(VAddU32(dst=vgpr(vAddrScratch), src0=vgpr(addrDVgpr), src1=vgpr(vRowDelta),
                         comment=f"adjusted D addr = addrDVgpr + {deltaStr}"))
    if not skipAddr and vAddrScratch in (self.cvtVgprStruct.vgprAddrScratch,
                                         getattr(self.cvtVgprStruct, "vgprPairAddrRing", -1)):
      self.parentWriter.states.subtileCachelineAlignVoffHoisted = None   # that register was just rewritten
    if hoistAddr and not skipAddr:
      self.parentWriter.states.subtileHoistedAddrArm = self.parentWriter.states.subtileStoreArmId
      self.parentWriter.states.subtileHoistedAddrDVgpr = addrDVgpr
      self.parentWriter.states.subtileHoistedAddrBlockN = blockIdxN
    if useAlign8:
      # Scratch, not tmpS01/tmpS23: those hold the delayed incrementToNextRow
      # primer, which under CompactLoopStore has to survive this store. The
      # allocation is held until Phase2 has applied the mask.
      self._pairedStoreMaskSgpr = self._epilogScratchSgpr(2*self.laneSGPRC)
      self._emitAlign8ExecMask(module, self._pairedStoreMaskSgpr,
                               self._pairedStoreMaskSgpr + 1*self.laneSGPRC,
                               blockIdxM, blockIdxN,
                               mGuardOffset=2, rowScaleShift=1)

    assert not any(isinstance(i, SBarrier) for i in module.flatitems()), \
      "PostLoopStoreInNll Phase1 must be barrier-free (no s_barrier in the MFMA-interleaved store)"
    return module

  def _epilogueNtd(self) -> int:
    """NonTemporalD for the fused store's D writes."""
    return int(self.kernel["NonTemporalD"])

  def _emit16bitSubtilePairedStorePhase2(self, addrCalc, tt0: int = 0, pending_lgkm=None, interior: bool = False, forceSlc: bool = False, vPackOverride=None, emitStore: bool = True) -> Module:
    """Phase 2 (consume) of the paired dwordx4 store — see _emit16bitSubtilePairedStore.

    Emits, with NO s_barrier:
      * fallback only, s_waitcnt lgkmcnt(N): drain this pair's 4 ds_bpermute.  N defaults to 0
                               (monolithic post-loop store).  The NLL injector passes
                               pending_lgkm (outstanding LDS ops incl. this pair's 4
                               bpermutes), so N = pending_lgkm - 4 drains exactly this
                               pair without over-waiting on unrelated operand ds_reads.
      * 2x v_permlane16_swap_b32 (gfx950) or v_permlane32_swap_b32 (fallback)
      * buffer_store_dwordx4     : write 8 16bit values (2-aligned src)
      * s_nop 0                  : load-bearing WAR fence — the next pair's Phase 1
                                   cvt must not overwrite vPack before the store has
                                   latched its source VGPRs.

    Consumes the vPack / vgprAddrScratch / align8-mask state produced by Phase 1.
    """
    module = Module("16bitSubtilePairedStorePhase2")

    ntd = self._epilogueNtd()
    isGlc = bool(ntd & 0x1)
    isSlc = bool((ntd & 0x2) or forceSlc)
    isNT  = bool(ntd & 0x4)

    vPack        = self.cvtVgprStruct.vgprBf16Temp if vPackOverride is None else vPackOverride
    vAddrScratch = self.cvtVgprStruct.vgprAddrScratch

    bpeCurr = self.parentWriter.states.bpeCexternal
    bpeDest = self.parentWriter.states.bpeCexternalGSU1
    globalOffset = addrCalc.globalOffset * bpeDest // bpeCurr
    # Must match Phase1's predicate exactly: Phase1 produces the mask in the scratch
    # pair it allocated, and this is its only consumer (see the Phase1 note).
    # A fully-interior block yields exec mask -1 (no lanes disabled), and in the full-tile
    # fused store the mask is all-ones for every block, so either alone elides it.
    useAlign8 = (self.parentWriter.states.storeAlign8 and not interior
                 and not self._fusedFullTileNoGuards())

    # Two-permlane16 shuffle in place of
    # the LDS round-trip.  No ds_bpermute was issued in Phase1, so there is no lgkmcnt
    # to drain; two v_permlane16_swap assemble the eight rows directly.
    if getattr(self, "_permlane16Active", False):
      module.addComment1("v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute)")
      module.add(VPermlane16SwapB32(dst=self._vPackReg(vPack, 0), src=self._vPackReg(vPack, 2), comment="swap dwords 0↔2"))
      module.add(VPermlane16SwapB32(dst=self._vPackReg(vPack, 1), src=self._vPackReg(vPack, 3), comment="swap dwords 1↔3"))
    else:
      if pending_lgkm is None:
        module.add(SWaitCnt(dscnt=0, comment="wait for ds_bpermute (lgkmcnt=0)"))
      else:
        dscnt = pending_lgkm - 4
        module.add(SWaitCnt(dscnt=dscnt, comment=f"wait for this pair's 4 ds_bpermute (lgkmcnt={dscnt})"))

      module.addComment1("v_permlane32_swap_b32: swap across lane-32 boundary")
      module.add(VPermlane32SwapB32(dst=self._vPackReg(vPack, 0), src=self._vPackReg(vPack, 2), comment="swap dwords 0↔2"))
      module.add(VPermlane32SwapB32(dst=self._vPackReg(vPack, 1), src=self._vPackReg(vPack, 3), comment="swap dwords 1↔3"))

    if not emitStore:
      # Store cacheline align: the caller blends this quad with its line partner and issues the stores.
      assert not useAlign8, "prepare-only Phase2 is for the mask-free paths"
      # Woven store cacheline align: this is Phase2a. The quad is permlaned and store-ready; its
      # buffer_store is deferred (_emit16bitSubtilePairedStorePhase2b). The module name stays
      # "16bitSubtilePairedStorePhase2" so the convert interleave still finds this pair.
      assert not any(isinstance(i, SBarrier) for i in module.flatitems()), \
        "PostLoopStoreInNll Phase2a must be barrier-free"
      return module

    if useAlign8:
      module.add(self.getEdgeMovInstType()(EXEC(), sgpr(self._pairedStoreMaskSgpr, self.laneSGPRC), "apply exec mask"))

    module.addComment1("buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src)")
    _soff, _soffTmp = self._subtileStoreSoffset(module, addrCalc)
    module.add(BufferStoreB128(
      src=self._vPackReg(vPack, 0, 4),
      vaddr=vgpr(vAddrScratch),
      saddr=sgpr("SrdD", 4),
      soffset=_soff,
      mubuf=MUBUFModifiers(offen=True, offset12=globalOffset, glc=isGlc, slc=isSlc, nt=isNT),
      comment=f"16bit paired dwordx4 store tt0={tt0},{tt0+1}"
    ))
    if _soffTmp is not None:
      self._epilogScratchFree(_soffTmp)

    if useAlign8:
      module.add(self.getEdgeMovInstType()(EXEC(), -1, "restore exec"))
      self._epilogScratchFree(self._pairedStoreMaskSgpr)
      self._pairedStoreMaskSgpr = None

    # WAR hazard: buffer_store_dwordx4 reads vPack[0:3] as source operands.
    # The next paired store's v_cvt_pk_bf16_f32 will overwrite vPack.
    # Insert nop to ensure the store has latched its source VGPRs.
    # A rotating ring hands the next store a different quad, so there is nothing
    # left for this wait state to fence.
    if not self._pairPackRotating():
      ws = serialStoreFenceWaitStates(self.kernel, self._weaveMfmaGroups())
      module.add(SNop(waitState=ws - 1, comment=f"{ws} wait state{'s' if ws > 1 else ''}: WAR hazard between store src and next pack dst"))

    assert not any(isinstance(i, SBarrier) for i in module.flatitems()), \
      "PostLoopStoreInNll Phase2 must be barrier-free (no s_barrier in the MFMA-interleaved store)"
    return module

  def _emit16bitSubtilePairedStorePhase2b(self, addrCalc, tt0: int = 0, forceSlc: bool = False,
                                          vPackOverride=None, vAddrScratchOverride=None) -> Module:
    """Phase2b (STAGGERED store only): the deferred buffer_store_dwordx4 split off from
    Phase2. Emitted as a SIBLING module named "16bitSubtilePairedStorePhase2b" (outside
    the woven module) so the convert-interleave is untouched. Consumes the fully-permlaned
    vPack and the per-pair address slot captured from the pair's Phase1/Phase2a.
    Only reached on the full-tile permlane16 arm (useAlign8 is False there), so no exec
    mask is involved. Followed by the WAR wait states the store needs when its soffset
    is not an SGPR."""
    module = Module("16bitSubtilePairedStorePhase2b")
    ntd = self._epilogueNtd()
    isGlc = bool(ntd & 0x1)
    isSlc = bool((ntd & 0x2) or forceSlc)
    isNT  = bool(ntd & 0x4)
    vPack        = self.cvtVgprStruct.vgprBf16Temp if vPackOverride is None else vPackOverride
    vAddrScratch = self.cvtVgprStruct.vgprAddrScratch if vAddrScratchOverride is None else vAddrScratchOverride
    bpeCurr = self.parentWriter.states.bpeCexternal
    bpeDest = self.parentWriter.states.bpeCexternalGSU1
    globalOffset = addrCalc.globalOffset * bpeDest // bpeCurr
    module.addComment1("buffer_store_dwordx4 (deferred): write 8 16bit values (4 dwords, 2-aligned src)")
    _soff, _soffTmp = self._subtileStoreSoffset(module, addrCalc)
    module.add(BufferStoreB128(
      src=self._vPackReg(vPack, 0, 4),
      vaddr=vgpr(vAddrScratch),
      saddr=sgpr("SrdD", 4),
      soffset=_soff,
      mubuf=MUBUFModifiers(offen=True, offset12=globalOffset, glc=isGlc, slc=isSlc, nt=isNT),
      comment=f"16bit paired dwordx4 store (deferred) tt0={tt0},{tt0+1}"
    ))
    # gfx940+: a VALU overwriting the data of a store wider than 8 bytes needs 2 wait
    # states, unless the store's soffset is an SGPR, where the hazard does not exist.
    if _soffTmp is not None:
      self._epilogScratchFree(_soffTmp)
    else:
      module.add(SNop(waitState=1, comment="2 wait states: WAR hazard between deferred store src and next pack dst"))
    assert not any(isinstance(i, SBarrier) for i in module.flatitems()), \
      "PostLoopStoreInNll Phase2b must be barrier-free"
    return module

  # -------------------------------------------------------------------------
  # SubtileBpermutePipelining (quest): split the paired-store transpose into an
  # ISSUE phase (pack + ds_bpermute + address) and a COMMIT phase (wait + permlane
  # + store), so a depth-2 double-buffered driver can overlap group N+1's issue
  # with group N's ds_bpermute LDS round-trip — collapsing the per-group
  # s_waitcnt lgkmcnt(0) stall that dominates the interior STORE phase.  Only used
  # on the guard-free/mask-free interior fast-path (interior=True), where the store
  # sequence is homogeneous (no exec mask, no OOB branches).
  # -------------------------------------------------------------------------
  def _emitPairedStoreIssue(self, vPack: int, vAddrScratch: int, addrCalc, sumIdx0: int, sumIdx1: int, prefixOffset: int, tt0: int):
    """ISSUE half of the pipelined paired store: pack 8 f32 -> 4 dwords into vPack,
    post the 4 in-place ds_bpermute, and compute the adjusted D address into
    vAddrScratch (overlaps the in-flight bpermute).  Does NOT wait/permute/store.
    Returns (module, globalOffset) — globalOffset is carried to the COMMIT half."""
    module = Module("pairedStoreIssue")
    isFp16 = self.kernel["ProblemType"]["DestDataType"].isHalf()
    VCvtPkF32to16 = VCvtPkF32toFP16 if isFp16 else VCvtPkF32toBF16
    typeStr = "fp16" if isFp16 else "bf16"
    vPermAddr = self.cvtVgprStruct.vgprPermAddr
    vLGDelta  = self.cvtVgprStruct.vgprLaneGroupDelta
    addrDVgpr = addrCalc.addrDVgpr

    def vc(sumIdx, vi):
      return vgpr("ValuC+" + str(sumIdx + vi - prefixOffset))

    module.addComment1(f"[pipeline] ISSUE tt0={tt0}: pack 8 f32 -> 4 {typeStr} dwords + ds_bpermute (buf v{vPack})")
    module.add(VCvtPkF32to16(dst=vgpr(vPack+0), src0=vc(sumIdx0, 0), src1=vc(sumIdx0, 1), comment=f"sba=0 tt0={tt0}[0:1] -> {typeStr}"))
    module.add(VCvtPkF32to16(dst=vgpr(vPack+1), src0=vc(sumIdx0, 2), src1=vc(sumIdx0, 3), comment=f"sba=0 tt0={tt0}[2:3] -> {typeStr}"))
    module.add(VCvtPkF32to16(dst=vgpr(vPack+2), src0=vc(sumIdx1, 0), src1=vc(sumIdx1, 1), comment=f"sba=1 tt0={tt0}[0:1] -> {typeStr}"))
    module.add(VCvtPkF32to16(dst=vgpr(vPack+3), src0=vc(sumIdx1, 2), src1=vc(sumIdx1, 3), comment=f"sba=1 tt0={tt0}[2:3] -> {typeStr}"))

    module.addComment1("ds_bpermute in-place: gather packed dwords from partner lane-group")
    for k in range(4):
      module.add(DSBPermuteB32(dst=vgpr(vPack+k), src0=vgpr(vPermAddr), src1=vgpr(vPack+k), comment=f"perm dword {k}"))

    bpeCurr = self.parentWriter.states.bpeCexternal
    bpeDest = self.parentWriter.states.bpeCexternalGSU1
    globalOffset = addrCalc.globalOffset * bpeDest // bpeCurr
    addrScaleShift = int(log2(bpeCurr // bpeDest)) if bpeCurr > bpeDest else 0
    if addrScaleShift:
      module.add(VLShiftRightB32(dst=vgpr(vAddrScratch), shiftHex=addrScaleShift, src=vgpr(addrDVgpr),
                                 comment=f"scale addrDVgpr bpe {bpeCurr}->{bpeDest}"))
      module.add(VAddU32(dst=vgpr(vAddrScratch), src0=vgpr(vAddrScratch), src1=vgpr(vLGDelta),
                         comment="adjusted D addr = scaled addrDVgpr + lane_group*8"))
    else:
      module.add(VAddU32(dst=vgpr(vAddrScratch), src0=vgpr(addrDVgpr), src1=vgpr(vLGDelta),
                         comment="adjusted D addr = addrDVgpr + lane_group*8"))
    return module, globalOffset

  def _emitPairedStoreCommit(self, vPack: int, vAddrScratch: int, globalOffset: int, tt0: int,
                             dscnt: int, addrCalc, forceSlc: bool = False):
    """COMMIT half of the pipelined paired store: wait for this group's ds_bpermute
    (leaving `dscnt` younger ds ops in flight), do the 2 permlane swaps, and emit the
    dwordx4 store.  `dscnt` = number of ds_bpermute from LATER groups still in flight
    (4 per pipelined group; 0 at the pipeline drain)."""
    module = Module("pairedStoreCommit")
    ntd = self._epilogueNtd()
    isGlc = bool(ntd & 0x1)
    isSlc = bool((ntd & 0x2) or forceSlc)   # forceSlc: FusedGemmA2A PUSH pass must bypass L2 -> HBM
    isNT  = bool(ntd & 0x4)
    module.add(SWaitCnt(dscnt=dscnt, comment=f"[pipeline] wait this group's ds_bpermute; {dscnt} younger ds in flight (tt0={tt0})"))
    module.addComment1("v_permlane32_swap_b32: swap across lane-32 boundary")
    module.add(VPermlane32SwapB32(dst=vgpr(vPack+0), src=vgpr(vPack+2), comment="swap dwords 0<->2"))
    module.add(VPermlane32SwapB32(dst=vgpr(vPack+1), src=vgpr(vPack+3), comment="swap dwords 1<->3"))
    module.addComment1("buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src)")
    _soff, _soffTmp = self._subtileStoreSoffset(module, addrCalc)
    module.add(BufferStoreB128(
      src=self._vPackReg(vPack, 0, 4),
      vaddr=vgpr(vAddrScratch),
      saddr=sgpr("SrdD", 4),
      soffset=_soff,
      mubuf=MUBUFModifiers(offen=True, offset12=globalOffset, glc=isGlc, slc=isSlc, nt=isNT),
      comment=f"[pipeline] 16bit paired dwordx4 store tt0={tt0},{tt0+1}"
    ))
    if _soffTmp is not None:
      self._epilogScratchFree(_soffTmp)
    # WAR: the store reads vPack; the next same-buffer pack (2 groups later) overwrites it.
    module.add(SNop(waitState=0, comment="1 wait state: WAR store src -> next same-buffer pack dst"))
    return module

  def _emitPlsinStageBoundary(self, module: Module, element):
    """Mark where this element crosses into the next compute partition.

    The marker is an empty Module that emits nothing; the scheduler cuts the
    finished store on it to build the per-partition stages.
    """
    tt1PerStage = getattr(self.parentWriter.states, "subtileStoreTt1PerStage", 0)
    tt0PerStage = getattr(self.parentWriter.states, "subtileStoreTt0PerStage", 0)
    if not tt1PerStage or not tt0PerStage:
      return
    numStagesM = max(1, getattr(self.parentWriter.states, "subtileStoreStagesM", 1))
    # The stage index may only advance. A cut is a relocation, so the pieces have to
    # stay in program order, and the element N groups are not globally monotone --
    # they run 0,1,..,7 and then restart, both within the batch sequence and across
    # later store paths. Reopening an earlier stage would hoist those stores above
    # the address state they inherit (deferred SrdD row increments, the reused
    # lane-adjusted base) AND above the MFMAs that still have to write their
    # accumulators, so the high-water mark lives on the writer state to survive the
    # per-batch rebuild of this object. Suppressed markers simply leave their stores
    # in the latest stage, which is always late enough to be correct.
    #
    # M fastest, matching _partition_tile_range's pi = piM + piN * numPartitionsM,
    # because the stages are injected into the loop keyed by that pi. Under an
    # M split the elements arrive p0,p1,p0,p1 within each N group and the second
    # visit to p0 is the suppressed case above.
    stage = element[1] // tt0PerStage + (element[0] // tt1PerStage) * numStagesM
    if stage <= self.parentWriter.states.subtileStoreStageHighWater:
      return
    self.parentWriter.states.subtileStoreStageHighWater = stage
    module.add(Module(f"PlsinStageBoundary{stage}"))

  def _vPackReg(self, vPack, k, n=1):
    """Pack-quad register k (width n). vPack is either a plain int base (the
    dedicated pack ring -- physical VGPR vPack+k) or a lease tuple (kind, base):
    kind 'v' -> physical VGPR base+k; kind 'c' -> symbolic ValuC+(base+k) (a dead
    accumulator slot leased by the epilogue allocator). For a plain int this is
    exactly vgpr(vPack+k, n), so the default (unleased) path is byte-identical."""
    if isinstance(vPack, tuple):
      kind, base = vPack
      if kind == 'c':
        return vgpr("ValuC+" + str(base + k), n)
      return vgpr(base + k, n)
    return vgpr(vPack + k, n)

  def _cachelineAlignLineStartParity(self) -> int:
    """Pair-in-column index parity (0/1) of the pair holding the FIRST half of a 128B line.
    Fixed 0: correct for every wave when MIWaveTile[0] % 4 == 0. The plain interior body
    selects it per wave instead where that does not hold (_cachelineAlignLineStartSelector)."""
    return 0

  def _cachelineAlignStoreNow(self, module, addrCalc, tt0, forceSlc, vPack, vAddr, tag):
    ntd = self._epilogueNtd()
    bpeCurr = self.parentWriter.states.bpeCexternal
    bpeDest = self.parentWriter.states.bpeCexternalGSU1
    _soff, _soffTmp = self._subtileStoreSoffset(module, addrCalc)
    module.add(BufferStoreB128(
      src=self._vPackReg(vPack, 0, 4), vaddr=vgpr(vAddr), saddr=sgpr("SrdD", 4), soffset=_soff,
      mubuf=MUBUFModifiers(offen=True, offset12=addrCalc.globalOffset * bpeDest // bpeCurr,
                           glc=bool(ntd & 0x1), slc=bool((ntd & 0x2) or forceSlc), nt=bool(ntd & 0x4)),
      comment=f"16bit paired dwordx4 store ({tag}) tt0={tt0},{tt0+1}"))
    if _soffTmp is not None:
      self._epilogScratchFree(_soffTmp)

  def _emitCachelineAlignBlendAndStores(self, module, addrCalcA, tt0A, forceSlc, H, X, W, rebuildMask):
    """In-place DPP blend of two permlaned pack quads and the two full-line stores.
    H = pair A's quad (m-rows 0-31 of the line), X = pair B's quad (m-rows 32-63), W = a
    scratch vgpr name, T = vgprCachelineAlignTmp, address = vgprAddrScratch (only read).
    A paired store fills half of each 128B line; afterwards X holds the odd n-columns
    (stored first) and H the even n-columns, each a full line per lane pair:
      even lanes take A, odd lanes take B; the odd-column store shifts A down one lane.
    DPP is only legal on v_cndmask src0 with the select in VCC, and a cross-lane DPP read
    of an exec-inactive lane is wrong on gfx950, so EXEC must be full at the call site.
    rebuildMask: re-derive VCC before the second store (the staged store cuts a scheduler
    unit there, so nothing but H may be carried across)."""
    T = self.cvtVgprStruct.vgprCachelineAlignTmp
    addr = self.cvtVgprStruct.vgprAddrScratch
    module.add(VAndB32(dst=vgpr(T), src0=1, src1=vgpr("Serial"), comment="lane parity"))
    module.add(VCmpEQU32(dst=VCC(), src0=vgpr(T), src1=0, comment="VCC = even lanes"))
    for k in range(4):
      rA = self._vPackReg(H, k)
      rB = self._vPackReg(X, k)
      module.add(VMovB32(dst=vgpr(T), src=rA, dpp=DPPModifiers(quad_perm=[1,1,3,3]),
                         comment=f"align d{k}: save A odd n-cols into even lanes"))
      module.add(VCndMaskB32(dst=rA, src0=rB, src1=rA, src2=VCC(), dpp=DPPModifiers(quad_perm=[0,0,2,2]),
                             comment=f"align d{k}: store1 even<-A odd<-B[0,0,2,2]"))
      module.add(VCndMaskB32(dst=rB, src0=rB, src1=vgpr(T), src2=VCC(),
                             comment=f"align d{k}: store2 even<-A[1,1,3,3] odd<-B"))
    module.add(VAddU32(dst=vgpr(W), src0=vgpr(addr), src1=hex(64), comment="addr + 64B"))
    module.add(VMovB32(dst=vgpr(T), src=vgpr(addr), dpp=DPPModifiers(quad_perm=[1,1,3,3]),
                       comment="align voff2: addr perm [1,1,3,3]"))
    module.add(VCndMaskB32(dst=vgpr(T), src0=vgpr(W), src1=vgpr(T), src2=VCC(),
                           comment="align voff2: even<-perm addr, odd<-addr+64"))
    self._cachelineAlignStoreNow(module, addrCalcA, tt0A, forceSlc, X, T, "align store 2")
    if rebuildMask:
      module.add(VAndB32(dst=vgpr(T), src0=1, src1=vgpr("Serial"), comment="lane parity"))
      module.add(VCmpEQU32(dst=VCC(), src0=vgpr(T), src1=0, comment="VCC = even lanes"))
    module.add(VMovB32(dst=vgpr(T), src=vgpr(addr), dpp=DPPModifiers(quad_perm=[0,0,2,2]),
                       comment="align voff1: addr perm [0,0,2,2]"))
    module.add(VAddU32(dst=vgpr(T), src0=vgpr(T), src1=hex(64), comment="align voff1: perm addr + 64B"))
    module.add(VCndMaskB32(dst=vgpr(T), src0=vgpr(T), src1=vgpr(addr), src2=VCC(),
                           comment="align voff1: even<-addr, odd<-perm addr+64"))
    self._cachelineAlignStoreNow(module, addrCalcA, tt0A, forceSlc, H, T, "align store 1")

  def _plainCachelineAlignActive(self) -> bool:
    """Store cacheline align on the plain (non-fused) paired store's guard-free interior body."""
    return (storeCachelineAlignEnabled(self.kernel)
            and getattr(self, "_permlane16Active", False)
            and not self.parentWriter.states.subtileFusedFullTileStore
            and getattr(self.cvtVgprStruct, "vgprCachelineAlignTmp", -1) >= 0)

  def _emitPlainCachelineAlignPair(self, addrA, sA0, sA1, addrB, sB0, sB1, prefixOffset, tt0A, blockIdxN, forceSlc) -> Module:
    """Interior body of the plain store: align pair A (tt0A, tt0A+1) with pair B (tt0A+2,
    tt0A+3) of the same N-group. Both are in this batch with their epilogues (bias,
    activation, alpha) already applied; the interior body is only entered when every row
    and column of the batch is in bounds, so EXEC is full and there are no guards. Pair B
    is packed in place into its own ValuC registers, so no register is added."""
    module = Module("16bitSubtilePlainCachelineAlign")
    H = self.cvtVgprStruct.vgprBf16Temp
    X = ('c', sB0 - prefixOffset)
    W = "ValuC+" + str(sB1 - prefixOffset)
    for (ac, s0, s1, t, q) in ((addrA, sA0, sA1, tt0A, H), (addrB, sB0, sB1, tt0A + 2, X)):
      module.add(self._emit16bitSubtilePairedStorePhase1(
        ac, s0, s1, prefixOffset, tt0=t, blockIdxM=t, blockIdxN=blockIdxN, interior=True, vPackOverride=q))
      module.add(self._emit16bitSubtilePairedStorePhase2(ac, tt0=t, interior=True, forceSlc=forceSlc,
                                                         vPackOverride=q, emitStore=False))
    self._emitCachelineAlignBlendAndStores(module, addrA, tt0A, forceSlc, H, X, W, rebuildMask=False)
    # gfx940+: a VALU that overwrites the data of a store wider than 8 bytes needs 2 wait
    # states. The next line's first convert writes H straight after the store that read it.
    module.add(SNop(waitState=1, comment="2 wait states: WAR hazard between store src and next pack dst"))
    return module

  STAGED_UNIT_CUT = "[plsin-unit-cut]"

  def _stagedCachelineAlignActive(self) -> bool:
    """Store cacheline align on the STAGED fused store (block-scheduled tiles). Needs the 2-quad pack
    ring (one hold quad per stage parity) and the cacheline align temp, and no register beyond those."""
    c = self.cvtVgprStruct
    return (storeCachelineAlignEnabled(self.kernel)
            and bool(getattr(self.parentWriter.states, "subtileStoreStages", 0))
            and self._fusedFullTileNoGuards()
            and getattr(self, "_permlane16Active", False)
            and getattr(c, "vgprCachelineAlignTmp", -1) >= 0
            and getattr(c, "vgprPairPackRing", -1) >= 0)

  def _flushStagedHold(self) -> Module:
    """A held pair whose line partner never came: store it unblended."""
    hold = self.parentWriter.states.subtileStagedHold
    self.parentWriter.states.subtileStagedHold = None
    module = Module("16bitSubtileStagedHoldFlush")
    self._cachelineAlignStoreNow(module, hold["addrCalc"], hold["tt0"], hold["forceSlc"], hold["H"],
                       self.cvtVgprStruct.vgprAddrScratch, "staged hold flushed")
    return module

  def _emitStagedCachelineAlignPair(self, addrCalc, sumIdx0, sumIdx1, prefixOffset, tt0, blockIdxM, blockIdxN, forceSlc) -> Module:
    """Staged fused store with the store cacheline align. The scheduler cuts each stage into units
    (one per buffer_store, plus the cut tag below) and scatters them between the loop
    tail's MFMAs, where units of the NEIGHBOURING stage can land between them. So the only
    register live across units is the hold quad H, private to the stage parity (the two
    pack-ring quads). Everything else is used inside one unit: X (pair B packed in place
    into its own, now dead, ValuC registers), W (another dead ValuC register of pair B),
    the cacheline align temp and VCC.
      unit A : prep A -> H                      (no store)
      unit B : prep B -> X, blend (H<-store1, X<-store2), store 2
      unit S1: rebuild the mask and store-1 voffset, store 1 from H"""
    states = self.parentWriter.states
    c = self.cvtVgprStruct
    stage = states.subtileStoreStageHighWater
    H = c.vgprPairPackRing if stage % 2 else c.vgprBf16Temp
    X = ('c', sumIdx0 - prefixOffset)                 # cvt_pk in place: d_k reads only regs >= k
    W = "ValuC+" + str(sumIdx1 - prefixOffset)        # dead once pair B is packed
    addr = c.vgprAddrScratch
    bpeCurr = states.bpeCexternal
    bpeDest = states.bpeCexternalGSU1
    module = Module("16bitSubtileStagedCachelineAlign")
    hold = getattr(states, "subtileStagedHold", None)

    def prep(vPack):
      module.add(self._emit16bitSubtilePairedStorePhase1(
        addrCalc, sumIdx0, sumIdx1, prefixOffset, tt0=tt0, blockIdxM=blockIdxM, blockIdxN=blockIdxN,
        vPackOverride=vPack))
      module.add(self._emit16bitSubtilePairedStorePhase2(addrCalc, tt0=tt0, forceSlc=forceSlc,
                                                         vPackOverride=vPack, emitStore=False))

    if hold is not None:
      a = hold["addrCalc"]
      partner = (hold["stage"] == stage and hold["blockIdxN"] == blockIdxN
                 and tt0 == hold["tt0"] + 2 and a.addrDVgpr == addrCalc.addrDVgpr
                 and a.coordOffset1 == addrCalc.coordOffset1
                 and (addrCalc.globalOffset - a.globalOffset) * bpeDest // bpeCurr == 64)
      if not partner:
        module.add(self._flushStagedHold())
        hold = None
    if hold is not None:
      prep(X)
      self._emitCachelineAlignBlendAndStores(module, hold["addrCalc"], hold["tt0"], forceSlc, H, X, W,
                                   rebuildMask=True)
      states.subtileStagedHold = None
      return module

    tt0PerStage = getattr(states, "subtileStoreTt0PerStage", 0)
    lineStart = ((tt0 // 2) % 2 == self._cachelineAlignLineStartParity()
                 and tt0PerStage and (tt0 + 3) // tt0PerStage == tt0 // tt0PerStage)
    if lineStart:
      prep(H)
      last = [i for i in module.flatitems() if isinstance(i, VPermlane16SwapB32)][-1]
      last.comment = (last.comment or "") + " " + self.STAGED_UNIT_CUT
      states.subtileStagedHold = {"addrCalc": addrCalc, "tt0": tt0, "blockIdxN": blockIdxN,
                                  "stage": stage, "H": H, "forceSlc": forceSlc}
      return module
    # no line partner in this stage: self-contained store on the pair's own ValuC quad
    prep(X)
    self._cachelineAlignStoreNow(module, addrCalc, tt0, forceSlc, X, addr, "staged, unaligned")
    return module

  def _pairPackQuad(self, pairIdx=None):
    """Base vgpr of the 4-dword pack quad this paired store uses.

    A store cannot be scheduled away from the quad it packs into: the next
    store's v_cvt_pk overwrites it, so with one quad every paired store is
    pinned behind its predecessor's buffer_store. Rotating quads is what lets
    a store's pack run early and its store issue where there is MFMA cover.

    Like the unpaired ring, the counter lives on the writer state so it keeps
    rotating across the per-batch rebuild of this object.
    """
    # Woven store cacheline align: draw this woven pair's pack quad from a retired operand VGPR
    # (the free-list lease) instead of the dedicated pack ring. The lease is computed by
    # the planner in the first emit pass and keyed by pairIdx; only pairs whose drain
    # position has >=1 fully-retired aligned quad are present. Correctness hinges on the
    # leased quad being genuinely dead here (no woven MFMA at this pair or later reads it).
    if pairIdx is not None and storeCachelineAlignEnabled(self.kernel):
      _lease = getattr(self.parentWriter.states, "subtileWovenPackPlan", None)
      if _lease and pairIdx in _lease:
        return _lease[pairIdx]   # a retired operand VGPR base
    ring  = self.cvtVgprStruct.vgprPairPackRing
    if ring < 0:
      return self.cvtVgprStruct.vgprBf16Temp
    quads = self.cvtVgprStruct.numPairPackQuads
    slot  = self.parentWriter.states.subtilePairPackSlot % quads
    # Slot 0 is the cvt block's quad. Spending a register here costs batch size:
    # numElementsPerBatch is numVgprAvailable // numVgprsPerElement, and once it
    # falls below MIWaveTile[0] the alignment that keeps an (sba=0, sba=1) pair
    # inside one batch is skipped, the pair splits, and the store degrades to two
    # unpaired dwordx2 -- which is a miscompare, not just slower.
    return self.cvtVgprStruct.vgprBf16Temp if slot == 0 else ring + 4 * (slot - 1)

  def _advancePairPackQuad(self):
    self.parentWriter.states.subtilePairPackSlot += 1

  def _pairPackRotating(self) -> bool:
    """Whether consecutive paired stores land on different quads."""
    return self.cvtVgprStruct.vgprPairPackRing >= 0 and \
           self.cvtVgprStruct.numPairPackQuads > 1

  def _pairAddrSlot(self, pairIdx=None):
    """Single vgpr holding this paired store's adjusted D address. Rotated in
    lockstep with _pairPackQuad (same subtilePairPackSlot counter) so a deferred
    buffer_store(n-1) keeps pair (n-1)'s address while Phase1(n) writes pair n's.
    Slot 0 is the existing vgprAddrScratch, so the non-staggered path is unchanged."""
    ring = self.cvtVgprStruct.vgprPairAddrRing
    if ring < 0:
      return self.cvtVgprStruct.vgprAddrScratch
    # 2-deep rotation (slot 0 = vgprAddrScratch, slot 1 = ring), INDEPENDENT of the pack-ring
    # depth numPairPackQuads (which may be 1 on budget-tight kernels). Two adjacent deferred
    # pairs land on different address slots so Phase1(n+1) does not overwrite pair n's address
    # before its deferred store issues -- enabling the store/compute overlap.
    slot = self.parentWriter.states.subtilePairPackSlot % 2
    return self.cvtVgprStruct.vgprAddrScratch if slot == 0 else ring

  def _staggerStoreActive(self) -> bool:
    """Software-pipelined woven store: defer each pair's buffer_store by one pair so one
    fully-prepared pack quad is held live across a full iteration (the setup the woven
    align blends across). Full-tile arm only (no align8 mask / OOB branches crossing the
    phase boundary); permlane16 only. The held quad is a post-cvt bf16 pack quad in the
    dedicated ring or a retired operand lease -- not a ValuC accumulator -- so a later
    pair's bias/activation ValuC rewrite cannot clobber it."""
    return (self._weaveMode
            and self._fusedFullTileNoGuards()
            and getattr(self, "_permlane16Active", False)
            and bool(storeCachelineAlignEnabled(self.kernel)))

  PLAIN_ADDR = "plain"   # pending-store address slot: no register, computed at the store

  def _cachelineAlignVoffHoistKey(self, addrCalc):
    """Key under which the woven cacheline align's two blended store addresses stay valid, or None when
    the per-pair address is not invariant (then every pair keeps its own address slot).
    Invariant when addrDVgpr is materialized once and rows/N groups advance through SrdD."""
    c = self.cvtVgprStruct
    states = self.parentWriter.states
    if getattr(c, "vgprPairAddrRing", -1) < 0 or getattr(c, "vgprCachelineAlignTmp", -1) < 0:
      return None
    if states.bpeCexternal > states.bpeCexternalGSU1:
      return None
    if not (self.ss.optSingleColVgpr and self.ss.optSrdIncForRow
            and getattr(self.ss, "singleColDAddrUpdated", False)):
      return None
    return (getattr(states, "subtileStoreArmId", 0), addrCalc.addrDVgpr)

  def _staggerStartPair(self) -> int:
    """First pairIdx at which staggering begins. The cacheline align staggers from the first pair."""
    return 0

  @property
  def _pendingPhase2b(self):
    """Deferred buffer_store of the staggered store: (addrCalc, tt0, forceSlc, vPack,
    vAddrSlot, pairIdx) or None. Kept on the writer state so it survives the per-batch
    rebuild of this object (like subtilePairPackSlot)."""
    return getattr(self.parentWriter.states, "subtilePendingPhase2b", None)

  @_pendingPhase2b.setter
  def _pendingPhase2b(self, value):
    self.parentWriter.states.subtilePendingPhase2b = value

  def _deferredSrdDIncs(self):
    incs = getattr(self.parentWriter.states, "subtileDeferredSrdDIncs", None)
    if incs is None:
      incs = self.parentWriter.states.subtileDeferredSrdDIncs = []
    return incs

  def _addStoreSlot(self, tc, addrCalc, sumIdx, elementIdx=None, batchIdx=None, **kwargs):
    """parentWriter.addStore of a D / TD element; on a subtile kernel with the "modtile" ownership along M the address register is on the wave's mod tile for the store."""
    writer = self.parentWriter
    def store():
      return writer.addStore(self.kernel, self.ss, tc, addrCalc, sumIdx, self.tmpS01, self.edge, elementIdx, batchIdx, **kwargs)
    if modTileDim(writer, 0) is None:
      return store()
    module = Module("addStore modtile %s" % tc)
    shifted = SubtileModTileStore.modTileStoreShift(writer, self.kernel, module, self.ss, tc, addrCalc)
    module.add(store())
    SubtileModTileStore.modTileUnshift(writer, module, shifted)
    return module

  def _readCSlot(self, addrCalc, vc0, data, addrCVgpr, elementIdx, overrideAfterPrimerRows):
    """parentWriter.readInput of a C element, addressed like _addStoreSlot's store."""
    writer = self.parentWriter
    dataType = self.kernel["ProblemType"]["DestDataType"]
    def read():
      return writer.readInput(self.kernel, self.ss, 'C', dataType, addrCalc, vc0, data, self.gwvw, addrCVgpr, self.tmpS01,
                              elementIdx, self.batchIdx, overrideAfterPrimerRows=overrideAfterPrimerRows)
    if modTileDim(writer, 0) is None:
      return read()
    module = Module("readInput modtile C")
    shifted = SubtileModTileStore.modTileReadShift(writer, self.kernel, module, self.ss, 'C', dataType, addrCalc, addrCVgpr)
    module.add(read())
    SubtileModTileStore.modTileUnshift(writer, module, shifted)
    return module

  def _modTileVectorDelta(self, module, addrCalc, addrVgpr, dim):
    """Point an epilogue vector read (bias, ScaleAlphaVec) at a wave's mod tile.

    The vectors sit in LDS indexed by the row within the macrotile and are read
    through coord0-based addresses plus the slot's static offset.  Under the
    "modtile" ownership the last slot of wave w is tile W*(n-1)+w, which is
    (W-1)*(n-1) - w*(n-2) tiles past pair-part base + slot offset.  Adds that
    (per-wave) distance to the address register and returns the sgpr holding
    it for the caller to subtract again after the read, paired with the scratch
    to free (the distance itself may sit in the sgpr the store arm holds, see
    SubtileModTileStore.modTileDistBegin); None when the element is not a mod
    tile.

    Only a vector indexed along M (dim 0) moves with the ownership of M: one
    indexed along N is addressed from coord1 and the column offset, which the
    tiles a wave owns along M do not enter.  ("modtile" on N with a vector
    along N is refused per kernel, SubtileScaleEmit.oddScaleScheme.)
    """
    if dim != 0:
      return None
    if not self.ss.optSingleColVgpr:
      return None    # the per-element (edge) form reads through the element's own coord0
    if not isModSlot(self.parentWriter, 0, addrCalc.coordOffset0):
      return None
    tmpS = self._epilogScratchSgpr(1)
    sDelta = SubtileModTileStore.modTileDistScaled(self.parentWriter, module, self.kernel, 0, self.parentWriter.states.bpeCinternal, tmpS)
    module.add(VAddU32(dst=vgpr(addrVgpr), src0=vgpr(addrVgpr), src1=sgpr(sDelta),
                       comment="vector address of the wave's mod tile"))
    return (sDelta, tmpS)

  def _emitOrDeferSrdDInc(self, targetModule):
    """Emit the pending SrdD row advance -- unless a staggered store is still deferred.
    That store addresses its row through the SrdD cursor, so the advance has to wait
    until it has been issued; _commitPendingPhase2b emits the held advances right
    after the store. The pair preps in between never read SrdD."""
    inc = self._subtilePendingSrdDInc
    if inc is None:
      return
    self._subtilePendingSrdDInc = None
    if self._pendingPhase2b is not None:
      self._deferredSrdDIncs().append(inc)
    else:
      targetModule.add(inc)

  def _staggerConflicts(self, pending, pairIdx) -> bool:
    """True when pair `pairIdx` would overwrite a register the deferred store in `pending`
    still has to read: the same pack quad (unleased pairs fall back to one shared quad when
    the ring is 1 deep), a non-physical (ValuC) lease, or the same address slot."""
    _addrCalc, _tt0, _forceSlc, heldPack, heldAddr, _heldIdx, _meta = pending
    nextPack = self._pairPackQuad(pairIdx)
    if not isinstance(heldPack, int) or not isinstance(nextPack, int):
      return True
    if abs(heldPack - nextPack) < 4:
      return True
    if heldAddr == self.PLAIN_ADDR or _meta.get("hoist"):
      return False   # hoisted voffsets: a pair's prep writes no address register
    return self._pairAddrSlot(pairIdx) == heldAddr

  def _cachelineAlignPartners(self, pendA, pendB) -> bool:
    """True when the held pair A and the just-prepared pair B are the two halves of the
    same 128B lines in this wave, so the staggered store can DPP cacheline-align them.
    Anything else keeps the plain deferred store."""
    if not storeCachelineAlignEnabled(self.kernel) or pendA is None or pendB is None:
      return False
    addrA, tt0A, _fA, qA, aA, idxA, metaA = pendA
    addrB, tt0B, _fB, qB, aB, idxB, metaB = pendB
    if metaA["aligned"] or self.cvtVgprStruct.vgprCachelineAlignTmp < 0:
      return False
    if (tt0A // 2) % 2 != self._cachelineAlignLineStartParity() or tt0B != tt0A + 2 or idxB != idxA + 1:
      return False
    if metaA["blockIdxN"] != metaB["blockIdxN"] or addrA.addrDVgpr != addrB.addrDVgpr:
      return False
    if self._deferredSrdDIncs():
      return False
    if not isinstance(qA, int) or not isinstance(qB, int) or abs(qA - qB) < 4:
      return False
    if (aA == self.PLAIN_ADDR) != (aB == self.PLAIN_ADDR) or (aA == aB and aA != self.PLAIN_ADDR):
      return False
    bpeCurr = self.parentWriter.states.bpeCexternal
    bpeDest = self.parentWriter.states.bpeCexternalGSU1
    return (addrB.globalOffset - addrA.globalOffset) * bpeDest // bpeCurr == 64

  def _emitStaggerCachelineAlign(self, pendA, pendB) -> Module:
    """DPP cacheline align of two staggered half-line stores into two full-line stores, in place.
    A (held, m-rows 0-31) and B (fresh, m-rows 32-63) are both permlaned. Afterwards
    quad A / A's address slot hold store 1 (even n-columns), issued here; quad B / B's
    address slot hold store 2 (odd n-columns), left as the pending store so the cadence
    stays one buffer_store per pair. Lane geometry as the batch coalesce: even lanes
    take A, odd lanes take B; store 2 shifts A down one lane (quad_perm [1,1,3,3]).
    Requires full EXEC (full-tile arm). DPP is only legal on v_cndmask src0 with the
    select in VCC."""
    addrA, tt0A, forceSlc, qA, aA, _idxA, _metaA = pendA
    _addrB, tt0B, _fB, qB, aB, idxB, metaB = pendB
    T = self.cvtVgprStruct.vgprCachelineAlignTmp
    half = 64
    module = Module("16bitSubtileStaggerCachelineAlign")
    hoist = aA == self.PLAIN_ADDR
    key = self._cachelineAlignVoffHoistKey(addrA) if hoist else None
    voffLive = hoist and self.parentWriter.states.subtileCachelineAlignVoffHoisted == key
    if hoist:
      # Hoisted voffsets: both blended store addresses are the same for every cacheline align of this
      # store (only the MUBUF offset and SrdD change), so build them once, at the first cacheline align.
      aA, aB = self.cvtVgprStruct.vgprAddrScratch, self.cvtVgprStruct.vgprPairAddrRing
    if hoist and not voffLive:
      # Emitted here, ahead of the data blend: the address blend below reads this register
      # through DPP, and a DPP read needs 2 wait states after a VALU write to its source.
      module.add(VAddU32(dst=vgpr(aA), src0=vgpr(addrA.addrDVgpr), src1=vgpr(self.cvtVgprStruct.vgprPermAddr),
                         comment="align voff (once): adjusted D addr = addrDVgpr + (lane_group&1)*12rows"))
    mS = self._epilogScratchSgpr(self.laneSGPRC)
    module.add(SMovB32(dst=sgpr(mS), src=hex(0x55555555), comment="even-lane select mask lo32"))
    if self.laneSGPRC >= 2:
      module.add(SMovB32(dst=sgpr(mS+1), src=hex(0x55555555), comment="even-lane select mask hi32"))
    module.add(self.getEdgeMovInstType()(VCC(), sgpr(mS, self.laneSGPRC), "align blend-select mask -> VCC"))
    self._epilogScratchFree(mS)
    for k in range(4):
      rA = self._vPackReg(qA, k)
      rB = self._vPackReg(qB, k)
      module.add(VMovB32(dst=vgpr(T), src=rA, dpp=DPPModifiers(quad_perm=[1,1,3,3]),
                         comment=f"align d{k}: save A odd n-cols into even lanes"))
      module.add(VCndMaskB32(dst=rA, src0=rB, src1=rA, src2=VCC(), dpp=DPPModifiers(quad_perm=[0,0,2,2]),
                             comment=f"align d{k}: store1 even<-A odd<-B[0,0,2,2] tt0={tt0A}"))
      module.add(VCndMaskB32(dst=rB, src0=rB, src1=vgpr(T), src2=VCC(),
                             comment=f"align d{k}: store2 even<-A[1,1,3,3] odd<-B tt0={tt0B}"))
    if voffLive:
      module.addComment1(f"align voffsets hoisted: store1 v{aA}, store2 v{aB}")
      module.add(self._emit16bitSubtilePairedStorePhase2b(addrA, tt0=tt0A, forceSlc=forceSlc,
                                                          vPackOverride=qA, vAddrScratchOverride=aA))
      self._pendingPhase2b = (addrA, tt0A, forceSlc, qB, aB, idxB,
                              {"blockIdxN": metaB["blockIdxN"], "aligned": True, "hoist": True})
      return module
    module.add(VMovB32(dst=vgpr(T), src=vgpr(aA), dpp=DPPModifiers(quad_perm=[1,1,3,3]),
                       comment="align voff2: addr perm [1,1,3,3]"))
    module.add(VAddU32(dst=vgpr(aB), src0=vgpr(aA), src1=hex(half), comment=f"align voff2: addr + {half}B"))
    module.add(VCndMaskB32(dst=vgpr(aB), src0=vgpr(aB), src1=vgpr(T), src2=VCC(),
                           comment="align voff2: even<-perm addr, odd<-addr+half (held)"))
    module.add(VMovB32(dst=vgpr(T), src=vgpr(aA), dpp=DPPModifiers(quad_perm=[0,0,2,2]),
                       comment="align voff1: addr perm [0,0,2,2]"))
    module.add(VAddU32(dst=vgpr(T), src0=vgpr(T), src1=hex(half), comment=f"align voff1: perm addr + {half}B"))
    module.add(VCndMaskB32(dst=vgpr(aA), src0=vgpr(T), src1=vgpr(aA), src2=VCC(),
                           comment="align voff1: even<-addr, odd<-perm addr+half"))
    # store 1 now (quad A / slot A, A's offset); a queued SrdD advance cannot exist here
    # (_cachelineAlignPartners) so none is emitted behind it.
    module.add(self._emit16bitSubtilePairedStorePhase2b(addrA, tt0=tt0A, forceSlc=forceSlc,
                                                        vPackOverride=qA, vAddrScratchOverride=aA))
    # store 2 = quad B / slot B, still at A's offset and soffset: pending.
    if hoist:
      self.parentWriter.states.subtileCachelineAlignVoffHoisted = key
    self._pendingPhase2b = (addrA, tt0A, forceSlc, qB, aB, idxB,
                            {"blockIdxN": metaB["blockIdxN"], "aligned": True, "hoist": hoist})
    return module

  def _commitPendingPhase2b(self, pending=None):
    """Emit a deferred buffer_store as the sibling Phase2b Module, followed by any SrdD row
    advance that was held behind it. Emitted OUTSIDE the woven module so the convert
    interleave (_rewriteOneWovenPair, matched by child-module name) is untouched. With no
    arg, flushes and clears the writer's pending store (the drains). With an explicit
    `pending` (flush-last at the store call site), emits that captured pair's store and
    leaves the writer's pending alone -- it already holds the CURRENT pair's store."""
    if pending is None:
      pending = self._pendingPhase2b
      self._pendingPhase2b = None
    if pending is None:
      return Module("16bitSubtilePairedStorePhase2bEmpty")
    addrCalc, tt0, forceSlc, vPack, vAddrSlot, _pairIdx, _meta = pending
    module = Module("16bitSubtilePairedStorePhase2bCommit")
    if vAddrSlot == self.PLAIN_ADDR:
      # Unaligned store under hoisted voffsets: its plain address goes through the cacheline align temp.
      vAddrSlot = self.cvtVgprStruct.vgprCachelineAlignTmp
      module.add(VAddU32(dst=vgpr(vAddrSlot), src0=vgpr(addrCalc.addrDVgpr),
                         src1=vgpr(self.cvtVgprStruct.vgprPermAddr),
                         comment="adjusted D addr = addrDVgpr + (lane_group&1)*12rows (unaligned store)"))
    module.add(self._emit16bitSubtilePairedStorePhase2b(addrCalc, tt0=tt0, forceSlc=forceSlc,
                                                        vPackOverride=vPack, vAddrScratchOverride=vAddrSlot))
    incs = self._deferredSrdDIncs()
    for inc in incs:
      module.add(inc)
    del incs[:]
    return module

  def _emit16bitSubtileScalarStore(self, addrCalc, sumIdx0: int, prefixOffset: int, tt0: int = 0, blockIdxM: int = 0, blockIdxN: int = 0, interior: bool = False, forceSlc: bool = False) -> Module:
    """Emit a 16bit store for an orphan subtile element with no partner.

    Used when MIWaveTile[0] is odd and the last sba=0 element has no sba=1
    partner, or when batch boundaries split an (sba=0, sba=1) pair.

    The layout below is specific to the mfma instruction used here: lane l = LG*16 + r
    owns 4 output values at M-rows (LG*4 + 0..3) and a single N-column
    (l % 16 = r = lane_id & 15).  In column-major (row-first in memory) layout
    these 4 values ARE contiguous
    in memory (consecutive M-rows at fixed N-col), so we use 2x buffer_store_dwordx2
    after packing all 4 16bit values into 2 dwords.

    The per-lane vaddr encodes:
      vaddr = (lane_id & 15) * StrideD1J * bpe   [N-col byte offset within wave tile]
            + vLGDelta                            [LG*4 M-rows * bpe = LG*8 bytes]
            + wg0*MT0*bpe                         [workgroup M byte base]
            + waveId0 * waveM_stride * bpe        [M-wave byte offset within WG]
            + waveId1 * waveN_stride * StrideD1J * bpe  [N-wave byte offset]
    and a constant offset12 = globalOffset (encodes d0 M-tile position within wave).

    The SRD base encodes only wg1*MT1*StrideD1J*bpe (N workgroup offset).
    The M workgroup offset (wg0*MT0*bpe) and wave-within-WG offsets must be
    included in the vaddr explicitly.

    Args:
      addrCalc:     AddrCalculation for the element.
      sumIdx0:      elementSumIdx for the element.
      prefixOffset: parentWriter.states.c.startVgprValu (offset into ValuC).
      forceSlc:     force the slc bit regardless of NonTemporalD.
    """
    module = Module("16bitSubtileScalarStore")
    self.parentWriter.states.subtileCachelineAlignVoffHoisted = None   # reuses the address scratch
    isFp16 = self.kernel["ProblemType"]["DestDataType"].isHalf()
    # An orphan/scalar store changes the addressing context; drop any
    # hoisted paired-store base so the next paired store recomputes vAddrScratch.
    self.parentWriter.states.subtileHoistedAddrArm = -1
    self.parentWriter.states.subtileHoistedAddrDVgpr = -1
    self.parentWriter.states.subtileHoistedAddrBlockN = -1

    ntd = self._epilogueNtd()
    isGlc = bool(ntd & 0x1)
    isSlc = bool((ntd & 0x2) or forceSlc)
    isNT  = bool(ntd & 0x4)

    # align8 exec mask uses scratch, not tmpS01 (primer).
    tmpInrSgpr = self._epilogScratchSgpr(2*self.laneSGPRC)
    # Scratch vgprs from the cvtVgprStruct block (overwritten each call):
    #   vPack+0  : 16bit packed dword (vc=0,1)
    #   vPack+1  : wave ID scratch / 16bit packed dword (vc=2,3)
    #   vPack+2  : per-lane vaddr (N-col byte offset + M offsets)
    #   vPack+3  : temp for N-col byte offset computation
    vPack    = self.cvtVgprStruct.vgprBf16Temp
    vLGDelta = self.cvtVgprStruct.vgprLaneGroupDelta  # LG*4*bpe = LG*8 bytes (pre-computed)

    # addrCalc.globalOffset was computed with bpeCexternal (may be 4 for _GlobalAccumulation kernels),
    # but the 16bit orphan store always targets the final 16bit output (bpeCexternalGSU1=2).
    bpeCurr = self.parentWriter.states.bpeCexternal
    bpe     = self.parentWriter.states.bpeCexternalGSU1  # always 2 for 16bit dest
    globalOffset = addrCalc.globalOffset * bpe // bpeCurr

    def vc(vi):
      idx = sumIdx0 + vi - prefixOffset
      return vgpr("ValuC+" + str(idx))

    # Derive the D-stride sgpr name (e.g. "StrideDJ") the same way incrementToNextRow does.
    packedC1  = self.kernel["PackedC1IndicesX"]
    indexChar = self.parentWriter.states.indexChars[packedC1[0]]
    strideD1J = "StrideD%s" % indexChar

    ws     = self.kernel["WavefrontSize"]
    miwg0  = self.kernel["MIWaveGroup"][0]
    miwg1  = self.kernel["MIWaveGroup"][1]
    matM   = self.kernel["MatrixInstM"]
    matN   = self.kernel["MatrixInstN"]

    typeStr = "fp16" if isFp16 else "bf16"
    VCvtPkF32to16 = VCvtPkF32toFP16 if isFp16 else VCvtPkF32toBF16
    module.addComment1(f"{typeStr} orphan subtile tt0={tt0}: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2")

    # Build per-lane vaddr:
    #   vaddr = (lane_id & 15) * StrideD1J * bpe   [N-col]
    #         + vLGDelta                            [LG*4 M-rows = LG*8 bytes]
    #         + wg0*MT0*bpe                         [M-WG base]
    #         + waveId0*waveM_stride*bpe            [M-wave offset, if miwg0>1]
    #         + waveId1*waveN_stride*StrideD1J*bpe  [N-wave offset, if miwg1>1]
    #         + lsuGroup*sliceCols*StrideD1J*bpe     [LocalSplitU slice, if split]
    # The SRD already encodes wg1*MT1*StrideD1J*bpe (N-WG offset).
    #
    # This address is built from the lane rather than from the coord1
    # ComputeStoreVgprs produces, so the LocalSplitU terms it carries have to
    # be repeated here: the group index sits above waveId1 and must not leak
    # into it, and under a split store the group also owns only its own slice
    # of its wave's columns.
    from ..Components.Subtile.SubtileLsu import (lsuGroupCount, lsuStoreSliceCols,
                                                 wavesPerLsuGroup)
    lsuGroups = lsuGroupCount(self.kernel) if self.kernel["UseSubtileImpl"] else 1
    lsuSliceCols = lsuStoreSliceCols(self.kernel) if self.kernel["UseSubtileImpl"] else 0
    tmpS = tmpInrSgpr
    mt0bpe = self.kernel["MacroTile0"] * bpe

    module.addComment1("compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets]")

    # N-col byte offset: (lane_id & 15) * StrideD1J * bpe
    module.add(VAndB32(dst=vgpr(vPack+2), src0=15, src1=vgpr("Serial"),
                       comment="col_in_wave = lane_id & 15  (N-column index)"))
    module.add(VMulLOU32(dst=vgpr(vPack+3), src0=vgpr(vPack+2), src1=sgpr(strideD1J),
                         comment="col_in_wave * StrideD1J"))
    if bpe == 2:
      module.add(VLShiftLeftB32(dst=vgpr(vPack+2), shiftHex=1, src=vgpr(vPack+3),
                                comment="N_col_off = col_in_wave * StrideD1J * 2"))
    else:
      module.add(VMulLOU32(dst=vgpr(vPack+2), src0=vgpr(vPack+3), src1=bpe,
                           comment="N_col_off = col_in_wave * StrideD1J * bpe"))

    # Add LG M-row offset: vLGDelta = LG*4*bpe = LG*8 bytes (pre-computed at batch start)
    module.add(VAddU32(dst=vgpr(vPack+2), src0=vgpr(vPack+2), src1=vgpr(vLGDelta),
                       comment="vaddr += LG_M_off (= vLGDelta = LG*4*bpe)"))

    # Add M-WG offset: wg0 * MT0 * bpe
    module.add(SMulI32(dst=sgpr(tmpS), src0=sgpr("WorkGroup0"), src1=mt0bpe,
                       comment="wg0_M_off = WorkGroup0 * MT0 * bpe"))
    module.add(VAddU32(dst=vgpr(vPack+2), src0=vgpr(vPack+2), src1=sgpr(tmpS),
                       comment="vaddr += wg0_M_off"))

    # Add M-wave offset: waveId0 * MIWaveTile[0] * matM * bpe.
    if miwg0 > 1:
      wsLog2 = int(log2(ws))
      waveM_stride_bpe = self.kernel["MIWaveTile"][0] * matM * bpe
      modM = modTileDim(self.parentWriter, 0)
      if modM is not None:
        # "modtile" ownership.  Pair part: wave w starts at tile w*(n-1).  Mod
        # tile (the last slot): tile W*(n-1)+w, i.e. w + (W-1)*(n-1) tiles past
        # what the slot's own offset (n-1 tiles) already adds.
        numWavesM, waveTilesM = modM
        if blockIdxM == waveTilesM - 1:
          modTileRequire(self.parentWriter, tt0 == blockIdxM, "the single-tile store of slot %u is given tile %u" % (blockIdxM, tt0))
          waveM_stride_bpe = matM * bpe
          module.add(SMovB32(dst=sgpr(tmpS), src=modTileDistance(numWavesM, waveTilesM)[0] * matM * bpe,
                             comment="mod tile: (W-1)*(n-1) tiles"))
          module.add(VAddU32(dst=vgpr(vPack+2), src0=vgpr(vPack+2), src1=sgpr(tmpS),
                             comment="vaddr += mod tiles base"))
        else:
          waveM_stride_bpe = (waveTilesM - 1) * matM * bpe
      module.add(VLShiftRightB32(dst=vgpr(vPack+3), shiftHex=wsLog2, src=vgpr("Serial"),
                                 comment=f"waveId = Serial >> {wsLog2}"))
      if miwg0 & (miwg0 - 1) == 0:  # power of 2 — use AND mask
        module.add(VAndB32(dst=vgpr(vPack+3), src0=miwg0 - 1, src1=vgpr(vPack+3),
                           comment=f"waveId0 = waveId & {miwg0-1}"))
      else:
        raise NotImplementedError(f"Non-power-of-2 MIWaveGroup[0]={miwg0} not supported in orphan store")
      module.add(SMovB32(dst=sgpr(tmpS), src=waveM_stride_bpe,
                         comment=f"waveM_stride_bpe={waveM_stride_bpe}"))
      module.add(VMulLOU32(dst=vgpr(vPack+3), src0=vgpr(vPack+3), src1=sgpr(tmpS),
                           comment=f"wave_M_off = waveId0 * {waveM_stride_bpe}"))
      module.add(VAddU32(dst=vgpr(vPack+2), src0=vgpr(vPack+2), src1=vgpr(vPack+3),
                         comment="vaddr += wave_M_off"))

    # Add N-wave offset: waveId1 * MIWaveTile[1] * matN * StrideD1J * bpe.
    if miwg1 > 1:
      wsLog2 = int(log2(ws))
      waveN_stride_bpe = self.kernel["MIWaveTile"][1] * matN * bpe
      if modTileDim(self.parentWriter, 1) is not None:
        # "modtile" ownership: the pair part of wave w starts at tile w*(n-1); the
        # SrdD cursor carries the step onto the mod tile.
        modTileRequire(self.parentWriter, not self._subtileAbsRowAddr,
                       "the SrdD cursor carries the step onto the mod tile, and absolute row addressing does not walk it")
        waveN_stride_bpe = (self.kernel["MIWaveTile"][1] - 1) * matN * bpe
      module.add(VLShiftRightB32(dst=vgpr(vPack+3), shiftHex=wsLog2, src=vgpr("Serial"),
                                 comment=f"waveId = Serial >> {wsLog2}"))
      if miwg0 & (miwg0 - 1) == 0:  # miwg0 is power of 2
        module.add(VLShiftRightB32(dst=vgpr(vPack+3), shiftHex=int(log2(miwg0)),
                                   src=vgpr(vPack+3),
                                   comment=f"waveId1 = waveId / {miwg0}"))
      else:
        raise NotImplementedError(f"Non-power-of-2 MIWaveGroup[0]={miwg0} not supported in orphan store")
      if lsuGroups > 1:
        module.add(VAndB32(dst=vgpr(vPack+3), src0=miwg1 - 1, src1=vgpr(vPack+3),
                           comment=f"waveId1 &= {miwg1-1}, dropping the LocalSplitU group bits"))
      module.add(SMovB32(dst=sgpr(tmpS), src=waveN_stride_bpe,
                         comment=f"waveN_stride_bpe={waveN_stride_bpe}"))
      module.add(VMulLOU32(dst=vgpr(vPack+3), src0=vgpr(vPack+3), src1=sgpr(tmpS),
                           comment=f"waveId1 * {waveN_stride_bpe}"))
      module.add(VMulLOU32(dst=vgpr(vPack+3), src0=vgpr(vPack+3), src1=sgpr(strideD1J),
                           comment=f"wave_N_off = waveId1 * {waveN_stride_bpe} * StrideD1J"))
      module.add(VAddU32(dst=vgpr(vPack+2), src0=vgpr(vPack+2), src1=vgpr(vPack+3),
                         comment="vaddr += wave_N_off"))

    # Add the LocalSplitU slice offset: lsuGroup * sliceCols * StrideD1J * bpe.
    if lsuSliceCols:
      groupShift = int(log2(ws * wavesPerLsuGroup(self.kernel)))
      module.add(VLShiftRightB32(dst=vgpr(vPack+3), shiftHex=groupShift, src=vgpr("Serial"),
                                 comment=f"LSU group id = Serial >> {groupShift}"))
      module.add(SMovB32(dst=sgpr(tmpS), src=lsuSliceCols * bpe,
                         comment=f"sliceCols*bpe={lsuSliceCols * bpe}"))
      module.add(VMulLOU32(dst=vgpr(vPack+3), src0=vgpr(vPack+3), src1=sgpr(tmpS),
                           comment=f"lsuGroup * {lsuSliceCols * bpe}"))
      module.add(VMulLOU32(dst=vgpr(vPack+3), src0=vgpr(vPack+3), src1=sgpr(strideD1J),
                           comment=f"lsu_slice_off = lsuGroup * {lsuSliceCols * bpe} * StrideD1J"))
      module.add(VAddU32(dst=vgpr(vPack+2), src0=vgpr(vPack+2), src1=vgpr(vPack+3),
                         comment="vaddr += lsu_slice_off"))

    # Pack all 4 16bit values (consecutive M-rows at fixed N-col) into 2 dwords.
    # vc=0 → M-row+0 (lo16 of dword0), vc=1 → M-row+1 (hi16 of dword0)
    # vc=2 → M-row+2 (lo16 of dword1), vc=3 → M-row+3 (hi16 of dword1)
    #
    module.add(VCvtPkF32to16(dst=vgpr(vPack+0), src0=vc(0), src1=vc(1), comment=f"M-row+0/+1 -> {typeStr}"))
    module.add(VCvtPkF32to16(dst=vgpr(vPack+1), src0=vc(2), src1=vc(3), comment=f"M-row+2/+3 -> {typeStr}"))
    module.add(SNop(waitState=0, comment=f"delay after pk_{typeStr}"))

    # Skipped for a fully-interior block (mask == -1) and in the full-tile fused store,
    # where the mask is all-ones for every block.
    useAlign8 = (self.parentWriter.states.storeAlign8 and not interior
                 and not self._fusedFullTileNoGuards())
    if useAlign8:
      self._emitAlign8ExecMask(module, tmpInrSgpr, tmpInrSgpr+1*self.laneSGPRC, blockIdxM, blockIdxN,
                               mGuardOffset=1, rowScaleShift=2)
      module.add(self.getEdgeMovInstType()(EXEC(), sgpr(tmpInrSgpr, self.laneSGPRC), "apply exec mask"))

    module.addComment1(f"buffer_store_b64: write 4 {typeStr} M-rows at fixed N-col (orphan subtile)")
    _soff, _soffTmp = self._subtileStoreSoffset(module, addrCalc)
    module.add(BufferStoreB64(
      src=vgpr(vPack+0, 2),
      vaddr=vgpr(vPack+2),
      saddr=sgpr("SrdD", 4),
      soffset=_soff,
      mubuf=MUBUFModifiers(offen=True, offset12=globalOffset, glc=isGlc, slc=isSlc, nt=isNT),
      comment=f"orphan tt0={tt0} vc=0..3: 4 consecutive M-rows at fixed N-col"
    ))
    if _soffTmp is not None:
      self._epilogScratchFree(_soffTmp)

    if useAlign8:
      module.add(self.getEdgeMovInstType()(EXEC(), -1, "restore exec"))

    self._epilogScratchFree(tmpInrSgpr)
    return module

  def _emitAtomicAdd(self, module: Module):
    # The GSU slices accumulating into one D element run on different CUs, so on
    # architectures whose default atomic scope is CU-local the add has to be
    # widened to device scope or those slices never observe each other.
    atomicScope = CacheScope.SCOPE_DEV \
      if self.parentWriter.states.archCaps["DefaultScopeIsCULocal"] else CacheScope.SCOPE_NONE

    ########################################
    # first attempt write
    module.addComment1("issue first atomic writes")
    for elementIdx in range(len(self.batchElements)):
      addrCalc = self.ss.elementAddr[elementIdx]
      mask     = self.ss.elementMask[elementIdx]

      # apply in-bounds exec mask
      if self.edge:
        module.add(self.getEdgeMovInstType()(EXEC(), sgpr(mask, self.laneSGPRC), "sgprs -> exec (before atomic)"))

      for avi in range(0, self.gwvw // self.atomicW):
        sumIdxV = self.ss.elementSumIdx[elementIdx] + avi
        newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
        if self.parentWriter.do["GlobalWrite"]:
          if self.kernel["BufferStore"]:
            module.add(BufferAtomicAddF32(vgpr("ValuC+%u"%newSumIdxV), \
                         vgpr(addrCalc.addrDVgpr,1), \
                         sgpr("SrdD", 4), \
                         0,
                         MUBUFModifiers(offen=True, offset12=addrCalc.globalOffset, scope=atomicScope),
                         "attempt write avi=%u" % (avi)))
          else:
            pass # TODO:

    if self.edge:
      module.add(self.getEdgeMovInstType()(EXEC(), -1, "full mask -> exec"))

  def _emitAtomicPkAddBF16(self, module: Module):
    # One instruction accumulates atomicW==2 neighbouring free0 elements as a
    # single packed dword. Solution derivation enforces AF0EM>=2, so a pair
    # never straddles the end of a column into the next one.
    assert self.atomicW == 2 and self.gwvw == self.atomicW

    # Pack first, with exec still full: the atomic loop below leaves exec
    # holding the previous element's mask.
    module.addComment1("convert accumulators to packed bf16 pairs")
    for elementIdx in range(len(self.batchElements)):
      sumIdx     = self.ss.elementSumIdx[elementIdx]
      packTmpS01 = self._epilogScratchSgpr(self.laneSGPRC)
      # Packs in place: the pair at sumIdx/sumIdx+1 becomes one dword at sumIdx.
      module.add(self.packdata(self.gwvw, sumIdx, sumIdx, bf16CVTVgprStruct=self.cvtVgprStruct,
                               tmpS01=packTmpS01, laneSGPRC=self.laneSGPRC, inputPrefix="ValuC+",
                               prefixOffset=self.parentWriter.states.c.startVgprValu))
      self._epilogScratchFree(packTmpS01)

    # The GSU slices accumulating into one D element run on different CUs, so on
    # architectures whose default atomic scope is CU-local the add has to be
    # widened to device scope or those slices never observe each other.
    atomicScope = CacheScope.SCOPE_DEV \
      if self.parentWriter.states.archCaps["DefaultScopeIsCULocal"] else CacheScope.SCOPE_NONE

    module.addComment1("issue packed bf16 atomic writes")
    for elementIdx in range(len(self.batchElements)):
      addrCalc = self.ss.elementAddr[elementIdx]
      mask     = self.ss.elementMask[elementIdx]

      # apply in-bounds exec mask
      if self.edge:
        module.add(self.getEdgeMovInstType()(EXEC(), sgpr(mask, self.laneSGPRC), "sgprs -> exec (before atomic)"))

      newSumIdx = self.ss.elementSumIdx[elementIdx] - self.parentWriter.states.c.startVgprValu
      if self.parentWriter.do["GlobalWrite"]:
        if self.kernel["BufferStore"]:
          # No glc/temporal hint: we never read back the pre-add value.
          # This instruction is required only by the packed-bf16 atomic path.
          from rocisa.instruction import BufferAtomicPkAddBF16
          module.add(BufferAtomicPkAddBF16(vgpr("ValuC+%u"%newSumIdx), \
                       vgpr(addrCalc.addrDVgpr,1), \
                       sgpr("SrdD", 4), \
                       0,
                       MUBUFModifiers(offen=True, offset12=addrCalc.globalOffset, scope=atomicScope),
                       "attempt write"))
        else:
          pass # TODO:

    if self.edge:
      module.add(self.getEdgeMovInstType()(EXEC(), -1, "full mask -> exec"))

  def _emitCasAdd(self, module: Module):
    # TODO for atomic GWVW:
    #  - Use vi to compute addresses, sumIdx.
    #  - Need a solution for the mask.  Can move to all buffer or can fix?
    element = self.batchElements[0]
    d1 = element[0]
    d0 = element[1]
    vc1 = element[2]
    vc0 = element[3]
    labels = self.parentWriter.labels
    labelString = "Global_Write%s%s_%u_%u_%u_%u" % ("_Beta" if self.beta else "", "_Edge" if self.edge else "", vc0, vc1, d0, d1 )
    labelComment = "Global_Write (Beta) (Edge) vc0 vc1 d0 d1"
    label = Label(labels.getName(labelString), labelComment)
    labelString += "_EarlyExit"
    labelAfterAtomicLoop = Label(labels.getName(labelString), labelComment)

    ########################################
    # wait for batched load
    # TODO - we are always atomic here?
    module.add(SWaitCnt(vlcnt=0, vscnt=0, comment="wait C (atomic)"))
    ########################################
    # first attempt write
    module.addComment1("issue first atomic writes")
    for elementIdx, element in enumerate(self.batchElements):
      addrCalc = self.ss.elementAddr[elementIdx]
      mask = self.ss.elementMask[elementIdx]

      # apply in-bounds exec mask
      if self.edge:
        module.add(self.getEdgeMovInstType()(EXEC(), sgpr(mask, self.parentWriter.states.laneSGPRCount), "sgprs -> exec (before atomic)"))

      for avi in range(0, self.gwvw//self.atomicW):
        dataV = self.ss.elementData[elementIdx] + int(avi*self.ss.cfg.numVgprsPerDataPerVI)
        sumIdxV = self.ss.elementSumIdx[elementIdx] + avi
        ## number of src[s]/dst[s] register for DGEMM / SGEMM HGEMM
        vgprCnt = 2 if self.kernel["ProblemType"]["DestDataType"].isDouble() else 1
        if self.kernel["ProblemType"]["DestDataType"].numRegisters() < 1 and not self.kernel["_GlobalAccumulation"]:
          sumIdxV //= 2
        if self.kernel["ProblemType"]["DestDataType"].isDouble(): sumIdxV = sumIdxV * 2
        newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
        bpm = self.parentWriter.states.bpeCexternal * self.atomicW
        # Calculate vgpr Index for 32-bit/64-bit instruction
        # DGEMM use SRCS[2] register
        vgprIdx = 1*(bpm//4)
        # for atomic, data[1] = original c, data[0] = new c
        module.add(self._chooseAddForAtomic(self.kernel, \
                  vgpr(dataV+0,vgprCnt), vgpr(dataV+1*vgprIdx,vgprCnt), vgpr("ValuC+%u"%newSumIdxV,vgprCnt), \
                  "desired value avi=%u"%avi))

        # attempt write
        atomicDestVgpr = dataV if self.kernel["BufferStore"] else dataV+2
        if self.parentWriter.do["GlobalWrite"]:
          if self.kernel["BufferStore"]:
            # use cmpswap_x2 for DGEMM in CAS loop
            if self.kernel["ProblemType"]["DestDataType"].isDouble():
              module.add(BufferAtomicCmpswapB64(vgpr(dataV,4), \
                              vgpr(addrCalc.addrDVgpr,1), \
                              sgpr("SrdD", 4),  \
                              0,
                              MUBUFModifiers(offen=True, offset12=addrCalc.globalOffset, glc=True),
                              "attempt write avi=%u"%(avi)))
            else:
            # use cmpswap for SGEMM in CAS loop
              module.add(BufferAtomicCmpswapB32(vgpr(dataV,2), \
                           vgpr(addrCalc.addrDVgpr,1), \
                           sgpr("SrdD", 4), \
                           0, \
                           MUBUFModifiers(offen=True, offset12=addrCalc.globalOffset, glc=True), \
                           "attempt write avi=%u"%(avi)))
          else:
            module.add(FlatAtomicCmpswapB32(vgpr(atomicDestVgpr), \
                                            vgpr(addrCalc.addrDVgpr,2), \
                                            vgpr(dataV,2),
                                            FLATModifiers(glc=True),
                                            "attempt write"))
        else:
            # Fake successful CAS swap
            module.add(VMovB32(vgpr(atomicDestVgpr), vgpr(dataV+1), "Fake successful CAS" ))

    ########################################
    # wait for first attempt write
    module.add(SWaitCnt(vlcnt=0, vscnt=0, comment="wait for atomic writes"))
    ########################################
    # check first attempt
    module.addComment1("check success of writes, update masks")
    for elementIdx, element in enumerate(self.batchElements):
      mask = self.ss.elementMask[elementIdx]

      # calculate new masks
      if self.edge:
        module.add(self.getEdgeMovInstType()(EXEC(), sgpr(mask, self.laneSGPRC), "sgprs -> exec"))
        for avi in range(0, self.gwvw // self.atomicW):
          dataV = self.ss.elementData[elementIdx] + int(avi * self.ss.cfg.numVgprsPerDataPerVI)
          atomicDestVgpr = dataV if self.kernel["BufferStore"] else dataV+2
          # need to apply element mask before comparison
          # so that all valid lanes are doing the cmp
          if avi == 0:
            # use u64 for DGEMM
            if self.kernel["ProblemType"]["DestDataType"].isDouble():
              module.add(VCmpNeU64(sgpr(self.tmpS01, self.laneSGPRC), vgpr(atomicDestVgpr,2), \
                  vgpr(dataV+2,2), comment="c read during atomic == c read during prior load (avi=%u, first)"%avi))
            else:
              module.add(VCmpNeU32(sgpr(self.tmpS01, self.laneSGPRC), vgpr(atomicDestVgpr), \
                  vgpr(dataV+1), comment="c read during atomic == c read during prior load (avi=%u, first)"%avi))
          else:
            if self.kernel["ProblemType"]["DestDataType"].isDouble():
              module.add(VCmpNeU64(sgpr(self.tmpS23, self.laneSGPRC), vgpr(atomicDestVgpr,2), \
                  vgpr(dataV+2,2), comment="c read during atomic != c read during prior load"))
            else:
              module.add(VCmpNeU32(sgpr(self.tmpS23, self.laneSGPRC), vgpr(atomicDestVgpr), \
                  vgpr(dataV+1), comment="c read during atomic == c read during prior load (avi=%u)"%avi))
            module.add(self.getEdgeOrInstType()(sgpr(self.tmpS01, self.laneSGPRC), \
                  sgpr(self.tmpS01, self.laneSGPRC), sgpr(self.tmpS23, self.laneSGPRC), "combine with tmp mask"))

        module.add(self.getEdgeAndInstType()(sgpr(mask, self.laneSGPRC), sgpr(self.tmpS01, self.laneSGPRC), sgpr(mask,self.laneSGPRC), "inBounds & must try again"))

      else:
        for avi in range(0, self.gwvw//self.atomicW):
          dataV = self.ss.elementData[elementIdx] + int(avi*self.ss.cfg.numVgprsPerDataPerVI)
          atomicDestVgpr = dataV if self.kernel["BufferStore"] else dataV+2
          if self.kernel["ProblemType"]["DestDataType"].isDouble():
            module.add(VCmpNeU64(sgpr(mask, self.laneSGPRC), vgpr(atomicDestVgpr,2), \
                vgpr(dataV+2,2), comment="c read during atomic != c read during prior load"))
          else:
            module.add(VCmpNeU32(sgpr(mask, self.laneSGPRC), vgpr(atomicDestVgpr), \
                vgpr(dataV+1), comment="c read during atomic != c read during prior load"))

    # or masks together to check early exit
    module.addComment1("or masks to check for exit")
    module.add(self.getEdgeMovInstType()(sgpr(self.tmpS01, self.laneSGPRC), 0, "empty mask"))
    for elementIdx in range(0, len(self.batchElements)):
      mask = self.ss.elementMask[elementIdx]
      module.add(self.getEdgeOrInstType()(sgpr(self.tmpS01, self.laneSGPRC), sgpr(mask, self.laneSGPRC), sgpr(self.tmpS01, self.laneSGPRC), "or to add threads"))
    module.add(self.getSOrSaveExecType()(sgpr(self.tmpS23,self.laneSGPRC), sgpr(self.tmpS01,self.laneSGPRC), "apply combined mask"))
    module.add(SCBranchExecZ(labelAfterAtomicLoop.getLabelName(), "if exec is zero skip loop"))

    # begin atomic loop
    module.addComment1("atomic CAS loop")
    module.add(label)

    module.addComment1("apply updated masks and issue writes again")
    for elementIdx in range(0, len(self.batchElements)):
      addrCalc = self.ss.elementAddr[elementIdx]
      addr = addrCalc.addrDVgpr
      mask = self.ss.elementMask[elementIdx]
      vgprCnt = 2 if self.kernel["ProblemType"]["DestDataType"].isDouble() else 1   # number of registers for f32/f64
      bpm = self.parentWriter.states.bpeCexternal * self.atomicW
      vgprIdx = 1*(bpm//4)   # index register

      for avi in range(0, self.gwvw//self.atomicW):
        dataV = self.ss.elementData[elementIdx] + int(avi*self.ss.cfg.numVgprsPerDataPerVI)
        atomicDestVgpr = dataV if self.kernel["BufferStore"] else dataV+2
        sumIdxV = self.ss.elementSumIdx[elementIdx] + avi
        if self.kernel["ProblemType"]["DestDataType"].numRegisters() < 1 and not self.kernel["_GlobalAccumulation"]:
          sumIdxV //= 2
        if self.kernel["ProblemType"]["DestDataType"].isDouble():
          sumIdxV =  sumIdxV * 2
        newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu

        # apply mask for element
        module.add(self.getEdgeMovInstType()(EXEC(), sgpr(mask,self.laneSGPRC), "must try again"))
        if self.kernel["ProblemType"]["DestDataType"].isDouble():
          #64-bit C val move by 2 32-bit instructions
          module.add(VMovB32(vgpr(dataV+2), vgpr(atomicDestVgpr), "dataV+2 = tmp (new original C)" ))
          module.add(VMovB32(vgpr(dataV+3), vgpr(atomicDestVgpr+1), "dataV+3 = tmp (new original C)" ))
        else:
          module.add(VMovB32(dst=vgpr(dataV+1), src=vgpr(atomicDestVgpr), comment="dataV+1 = tmp (new original C)" ))
        module.add(self._chooseAddForAtomic(self.kernel, \
                        vgpr(dataV+0,vgprCnt), vgpr(dataV+1*vgprIdx,vgprCnt), vgpr("ValuC+%u"%newSumIdxV,vgprCnt), \
                        "newC = rC + originalC"))
        if self.parentWriter.do["GlobalWrite"]:
          if self.kernel["BufferStore"]:
            # Using no-ret version here?
            # cmpswap_x2 for DGEMM
            if self.kernel["ProblemType"]["DestDataType"].isDouble():
              module.add(BufferAtomicCmpswapB64(vgpr(dataV,4), \
                          vgpr(addr,1), \
                          sgpr("SrdD", 4), \
                          0,
                          MUBUFModifiers(offen=True, offset12=addrCalc.globalOffset, glc=True,),
                          "try again"))
            else:
              module.add(BufferAtomicCmpswapB32(
                          vgpr(dataV,2), \
                          vgpr(addr,1), \
                          sgpr("SrdD", 4), \
                          0,
                          MUBUFModifiers(offen=True, offset12=addrCalc.globalOffset, glc=True),
                          "try again"))
          else:
            module.add(FlatAtomicCmpswapB32(vgpr(atomicDestVgpr), \
                                            vgpr(addr,2), \
                                            vgpr(dataV,2), \
                                            FLATModifiers(glc=True), \
                                            "try again"))

    # wait for batched write
    module.add(SWaitCnt(vlcnt=0, vscnt=0, comment="wait for atomic writes"))
    # check batched write success
    module.addComment1("apply masks and check for success")
    for elementIdx in range(0, len(self.batchElements)):
      data = self.ss.elementData[elementIdx]
      mask = self.ss.elementMask[elementIdx]
      for avi in range(0, self.gwvw//self.atomicW):
        dataV = self.ss.elementData[elementIdx] + int(avi*self.ss.cfg.numVgprsPerDataPerVI)
        atomicDestVgpr = dataV if self.kernel["BufferStore"] else dataV+2

        # apply mask for element
        module.add(self.getEdgeMovInstType()(EXEC(), sgpr(mask,self.laneSGPRC), "must try again"))

        # compare success
        if self.kernel["ProblemType"]["DestDataType"].isDouble():
          module.add(VCmpNeU64(sgpr(self.tmpS01,self.laneSGPRC), vgpr(data+2,2), vgpr(atomicDestVgpr,2), \
              comment="c read during atomic != c read during prior load"))
        else:
          module.add(VCmpNeU32(sgpr(self.tmpS01,self.laneSGPRC), vgpr(data+1), vgpr(atomicDestVgpr), \
              comment="c read during atomic == c read during prior load"))
        # update element mask
        module.add(self.getEdgeAndInstType()(sgpr(mask,self.laneSGPRC), sgpr(self.tmpS01,self.laneSGPRC), sgpr(mask,self.laneSGPRC), "inBounds & must try again"))

    # or masks together
    module.addComment1("or masks to check for exit")
    module.add(self.getEdgeMovInstType()(sgpr(self.tmpS01,self.laneSGPRC), 0, "empty mask"))
    for elementIdx in range(0, len(self.batchElements)):
      mask = self.ss.elementMask[elementIdx]
      module.add(self.getEdgeOrInstType()(sgpr(self.tmpS01,self.laneSGPRC), sgpr(mask,self.laneSGPRC), sgpr(self.tmpS01,self.laneSGPRC), "or to add threads"))

    # apply combined masks and exit
    module.add(self.getSOrSaveExecType()(sgpr(self.tmpS23, self.laneSGPRC), sgpr(self.tmpS01,self.laneSGPRC), "apply combined mask"))
    module.add(SCBranchExecNZ(label.getLabelName(), "try again if not complete"))
    module.add(labelAfterAtomicLoop)
    module.add(self.getEdgeMovInstType()(EXEC(), -1, "full mask -> exec"))

  def _checkAtomicPreconditions(self) -> bool:
    if self.atomic:
      # all kinds of code relies on this assumption:
      if self.atomicW > self.gwvw:
        return False

      if self.parentWriter.states.useAtomicPkAddBF16:
        # A packed atomic always consumes an exact element pair.
        return self.atomicW == 2 and self.gwvw == self.atomicW

      if (self.kernel["ProblemType"]["DataType"].isHalf() or self.kernel["ProblemType"]["DataType"].isBFloat16()) \
        and not self.kernel["_GlobalAccumulation"]:
        return self.atomicW >= 2
    return True

  def _storeSyncOpt(self, module: Module):
    module.add(SSleep(self.kernel["StoreSyncOpt"] - 1, "optimization: sync and wait"))
    module.add(SBarrier())

  def _interleaveAlphaWithPack(self):
    # InterleaveAlpha==2: defer each element's alpha multiply to just before its own
    # conversion+pack (consumed in the store loop) instead of scaling all elements up
    # front. The deferred multiply is emitted before the beta*C add, bias, activation
    # and pack, so alpha still lands on the raw MI accumulator in every case. The main
    # win is register lifetime: an up-front scale of all elements can overwrite a
    # prior batch's store source registers while that store is still draining
    # (e.g. fp8 + GroupLoadStore), and this spreads the VALU out instead.
    return self.kernel["InterleaveAlpha"] == 2

  def _alignFirstSumIdxForPackedAlpha(self):
    # Bespoke kernels only: the alpha multiply pairs elements as v_pk_mul_f32 only
    # from an even register, so start each batch's store data on an even VGPR.
    computeType = self.kernel["ProblemType"]["ComputeDataType"]
    return bespokeNarrowing(self.kernel) and self.applyAlpha and self.codeMulAlpha is None \
      and self.kernel["InterleaveAlpha"] != 1 and self.kernel["_GlobalAccumulation"] != 'MultipleBuffer' \
      and len(self.batchElements) > 1 \
      and (computeType.isSingle() or (computeType.isHalf() and self.kernel["ProblemType"]["HighPrecisionAccumulate"]))

  def _applyAlpha(self, kernel, gwvw, elementSumIdx, elementIdx, tmpS01, usePK=False):
    module = Module("applyAlpha")

    if kernel["_GlobalAccumulation"] == 'MultipleBuffer':
      return module

    if self.parentWriter.do["ApplyAlpha"]:
      for vi in range(0, gwvw):
        sumIdxV = elementSumIdx[elementIdx] + vi

        if kernel["ProblemType"]["ComputeDataType"].isHalf() and not kernel["ProblemType"]["HighPrecisionAccumulate"]:
          # (h,h,h,h,h,h), internal alpha is f16 (2-16bits)
          if sumIdxV%2:
            newSumIdx = sumIdxV // 2 - self.parentWriter.states.c.startVgprValu
            module.add(VMulPKF16(dst=vgpr("ValuC+%u"%(newSumIdx)), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%(newSumIdx)), comment="*= alpha sumIdx=%u vi=%u"%(elementSumIdx[elementIdx], vi)))

        # Int8 (TODO- Int8x4 not checked, but should be OK)
        elif kernel["ProblemType"]["ComputeDataType"].isInt32():
          newSumIdx = sumIdxV - self.parentWriter.states.c.startVgprValu
          # below assume we use v_mul_lo_u32. Could also use v_mul_i32_i24.
          # module.add(VMulI32I24(dst=vgpr("ValuC+%u"%newSumIdx), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%newSumIdx), comment="*= alpha" )_
          module.add(VMulLOU32(dst=vgpr("ValuC+%u"%newSumIdx), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%newSumIdx), comment="*= alpha" ))
          if usePK:
            module.add(VMulLOU32(dst=vgpr("ValuC+%u"%(newSumIdx+1)), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%(newSumIdx+1)), comment="*= alpha" ))
          if self.parentWriter.db["ForceExpectedValue"]:
            module.add(VMovB32(dst=vgpr("ValuC+%u"%newSumIdx), src=self.parentWriter.db["ValueCExpectedValue"], comment="force expected value" ))
          if self.parentWriter.db["CheckValueC"]:
            module.add(SMovB32(dst=sgpr(tmpS01), src=self.parentWriter.db["ValueCExpectedValue"], comment="Move expected value"))
            module.add(self.parentWriter.getCmpAssert(self.parentWriter.asmAssert.eq, vgpr("ValuC+%u"%newSumIdx), sgpr(tmpS01)))

        # sgemm, HPA-bfgemm(b,b,b,b,s,s), and HPA-hgemm(h,h,h,h,s,s)
        # (h,h,h,h,h,h) + HPA (will be converted to (h,h,h,h,s,s)), internal alpha is single
        elif kernel["ProblemType"]["ComputeDataType"].isSingle() or (kernel["ProblemType"]["ComputeDataType"].isHalf() and kernel["ProblemType"]["HighPrecisionAccumulate"]):

          if kernel["ProblemType"]["DataType"].isInt8() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            if usePK or gwvw > 1:
              if vi % 2 == 0:
                module.add(VCvtI32toF32(dst=vgpr("ValuC+%u"%sumIdxV), src=vgpr("ValuC+%u"%sumIdxV), comment="convert to fp32" ))
                module.add(VCvtI32toF32(dst=vgpr("ValuC+%u"%(sumIdxV+1)), src=vgpr("ValuC+%u"%(sumIdxV+1)), comment="convert to fp32" ))
            else:
              module.add(VCvtI32toF32(dst=vgpr("ValuC+%u"%sumIdxV), src=vgpr("ValuC+%u"%sumIdxV), comment="convert to fp32" ))

          newSumIdx = sumIdxV - self.parentWriter.states.c.startVgprValu
          # Use pk if possible
          if usePK or gwvw > 1:
            if newSumIdx % 2 == 0:
              # The MXF4 store epilogue consumes the two halves independently, so
              # splitting the packed multiply lets each half issue as soon as its
              # accumulator lands instead of waiting for the pair. Everywhere else
              # the pair is consumed together and the packed form is strictly
              # cheaper, so keep it.
              if isMxf4SubtilePath(kernel):
                for pairIdx in range(2):
                  module.add(VMulF32(dst=vgpr("ValuC+%u"%(newSumIdx+pairIdx)), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%(newSumIdx+pairIdx)), comment="*= alpha"))
              else:
                module.add(VMulPKF32(dst=vgpr("ValuC+%u"%newSumIdx, 2), src0=sgpr("Alpha",2), src1=vgpr("ValuC+%u"%newSumIdx,2), vop3=VOP3PModifiers(op_sel_hi=[0,1,1]), comment="*= alpha (pk)"))
          else:
            module.add(VMulF32(dst=vgpr("ValuC+%u"%newSumIdx), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%newSumIdx), comment="*= alpha" ))
          if self.parentWriter.db["ForceExpectedValue"]:
            module.add(VMovB32(dst=vgpr("ValuC+%u"%newSumIdx), src=self.parentWriter.db["ValueCExpectedValue"], comment="force expected value" ))
          if self.parentWriter.db["ForceVSerial"]:
            module.add(VMovB32(dst=vgpr("ValuC+%u"%newSumIdx), src=vgpr("Serial"), comment="force expected value to serial" ))
          if self.parentWriter.db["CheckValueC"]:
            module.add(SMovB32(dst=sgpr(tmpS01), src=self.parentWriter.db["ValueCExpectedValue"], comment="Move expected value"))
            module.add(self.parentWriter.getCmpAssert(self.parentWriter.asmAssert.eq, vgpr("ValuC+%u"%newSumIdx), sgpr(tmpS01)))

        # dgemm
        elif kernel["ProblemType"]["ComputeDataType"].isDouble():
          newSumIdx = sumIdxV * 2 - self.parentWriter.states.c.startVgprValu
          module.add(VMulF64(dst=vgpr("ValuC+%u"%(newSumIdx),2), src0=sgpr("Alpha",2), src1=vgpr("ValuC+%u"%(newSumIdx),2), comment="*= alpha"))
          if usePK:
            module.add(VMulF64(dst=vgpr("ValuC+%u"%(newSumIdx+2),2), src0=sgpr("Alpha",2), src1=vgpr("ValuC+%u"%(newSumIdx+2),2), comment="*= alpha"))

        # single precision complex
        elif kernel["ProblemType"]["ComputeDataType"].isSingleComplex():
          newSumIdx = sumIdxV * 2 - self.parentWriter.states.c.startVgprValu
          tmpVgpr = self.parentWriter.vgprPool.checkOut(1, tag="_applyAlpha_tmpVgpr")
          module.add(VMovB32(dst=vgpr(tmpVgpr), src=vgpr("ValuC+%u"%(newSumIdx)), comment="store Cr"))
          module.add(VMulF32(dst=vgpr("ValuC+%u"%(newSumIdx)), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%(newSumIdx)), comment="*= alpha ( Cr = Ar * Cr)"))
          module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdx)), src0=(sgpr("Alpha+1").getMinus()), src1=vgpr("ValuC+%u"%(newSumIdx+1)), comment="*= alpha ( Cr += -Ai * Ci )"))
          module.add(VMulF32(dst=vgpr("ValuC+%u"%(newSumIdx+1)), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%(newSumIdx+1)), comment="*= alpha ( Ci = Ar * Ci)"))
          module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdx+1)), src0=sgpr("Alpha+1"), src1=vgpr(tmpVgpr), comment="*= alpha ( Ci += Ai * Cr_backup )"))
          if usePK:
            newSumIdx2 = newSumIdx + 2
            module.add(VMovB32(dst=vgpr(tmpVgpr), src=vgpr("ValuC+%u"%(newSumIdx2)), comment="store Cr"))
            module.add(VMulF32(dst=vgpr("ValuC+%u"%(newSumIdx2)), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%(newSumIdx2)), comment="*= alpha ( Cr = Ar * Cr)"))
            module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdx2)), src0=(sgpr("Alpha+1").getMinus()), src1=vgpr("ValuC+%u"%(newSumIdx2+1)), comment="*= alpha ( Cr += -Ai * Ci )"))
            module.add(VMulF32(dst=vgpr("ValuC+%u"%(newSumIdx2+1)), src0=sgpr("Alpha"), src1=vgpr("ValuC+%u"%(newSumIdx2+1)), comment="*= alpha ( Ci = Ar * Ci)"))
            module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdx2+1)), src0=sgpr("Alpha+1"), src1=vgpr(tmpVgpr), comment="*= alpha ( Ci += Ai * Cr_backup )"))
          self.parentWriter.vgprPool.checkIn(tmpVgpr)

        # double precision complex
        elif kernel["ProblemType"]["ComputeDataType"].isDoubleComplex():
          newSumIdx = sumIdxV * 4 - self.parentWriter.states.c.startVgprValu
          vtmp1 = self.parentWriter.vgprPool.checkOutAligned(2, 2, tag="_applyAlpha_vtmp1")
          vtmp2 = self.parentWriter.vgprPool.checkOutAligned(2, 2, tag="_applyAlpha_vtmp2")
          # tmp1 = a.real * b.real (t1 = Ar*Cr)
          module.add(VMulF64(dst=vgpr(vtmp1,2), src0=sgpr("Alpha+0",2), src1=vgpr("ValuC+%u"%(newSumIdx+0),2)))
          # tmp2 = a.imag * b.real (t2 = Ai*Cr)
          module.add(VMulF64(dst=vgpr(vtmp2,2), src0=sgpr("Alpha+2",2), src1=vgpr("ValuC+%u"%(newSumIdx+0),2)))
          # c.real = a.real * b.real - a.imag * b.imag = tmp1 - a.imag * b.imag (Cr = -Ai*Ci + t1).
          module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdx+0),2), src0=sgpr("Alpha+2",2), src1=vgpr("ValuC+%u"%(newSumIdx+2),2).getMinus(), src2=vgpr(vtmp1,2)))
          # c.imag = a.real * b.imag + a.imag * b.real = a.real * b.imag + tmp2 (Ci = Ar*Ci + t2).
          module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdx+2),2), src0=sgpr("Alpha+0",2), src1=vgpr("ValuC+%u"%(newSumIdx+2),2), src2=vgpr(vtmp2,2)))
          if usePK:
            newSumIdx2 = newSumIdx + 4
            # tmp1 = a.real * b.real
            module.add(VMulF64(dst=vgpr(vtmp1,2), src0=sgpr("Alpha+0",2), src1=vgpr("ValuC+%u"%(newSumIdx2+0),2)))
            # tmp2 = a.imag * b.real
            module.add(VMulF64(dst=vgpr(vtmp2,2), src0=sgpr("Alpha+2",2), src1=vgpr("ValuC+%u"%(newSumIdx2+0),2)))
            # c.real = a.real * b.real - a.imag * b.imag = tmp1 - a.imag * b.imag
            module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdx2+0),2), src0=sgpr("Alpha+2",2), src1=vgpr("ValuC+%u"%(newSumIdx2+2),2).getMinus(), src2=vgpr(vtmp1,2)))
            # c.imag = a.real * b.imag + a.imag * b.real = a.real * b.imag + tmp2
            module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdx2+2),2), src0=sgpr("Alpha+0",2), src1=vgpr("ValuC+%u"%(newSumIdx2+2),2), src2=vgpr(vtmp2,2)))
          self.parentWriter.vgprPool.checkIn(vtmp1)
          self.parentWriter.vgprPool.checkIn(vtmp2)
    return module

  def _addSumAlphaWithCBeta(self, kernel, ss, gwvw, elementIdx, vc0, tmpVgpr, cvtVgprStruct):
    module = Module("addSumAlphaWithCBeta #elementIdx%u, vc0 %u"%(elementIdx, vc0))
    for vi in range(0, gwvw):
      dataV = ss.elementData[elementIdx] + int(vi*ss.cfg.numVgprsPerDataPerVI)
      sumIdxV = ss.elementSumIdx[elementIdx] + vi
      if kernel["ProblemType"]["DestDataType"].isHalf():
        if not kernel["ProblemType"]["HighPrecisionAccumulate"]:
          if self.parentWriter.states.asmCaps["HasWMMA_V1"] and kernel["EnableMatrixInstruction"]:
            dataV = ss.elementData[elementIdx] + int(vi / 2 * ss.cfg.numVgprsPerDataPerVI)
            if (vi % 2) == 0:
              module.add(VMulPKF16(dst=vgpr(dataV), src0=sgpr("Beta"), src1=vgpr(dataV+0), \
                    comment="%s = C*beta ei=%u vi=%u"%(vgpr(dataV),elementIdx, vi)))
            else:
              module.add(VLShiftRightB32(dst=vgpr(dataV), shiftHex=16, src=vgpr(dataV), \
                    comment="shift 16bit to get next half of packed ValueC"))
            # dataV+0 = new c = old c*beta + rC
            module.add(VAddPKF16(dst=vgpr("ValuC+%u"%(sumIdxV)), src0=vgpr(dataV), src1=vgpr("ValuC+%u"%(sumIdxV)), \
                comment="sum*alpha + C*beta"))
          elif sumIdxV%2==0 or (not ss.cfg.halfDataRegPerVI and gwvw==1):
            newSumIdxV = sumIdxV // 2 - self.parentWriter.states.c.startVgprValu
            # dataV+0 = new c = old c*beta
            module.add(VMulPKF16(dst=vgpr(dataV), src0=sgpr("Beta"), src1=vgpr(dataV+0), \
                comment="%s = C*beta ei=%u vi=%u"%(vgpr(dataV),elementIdx, vi)))
            # dataV+0 = new c = old c*beta + rC
            module.add(VAddPKF16(dst=vgpr("ValuC+%u"%(newSumIdxV)), src0=vgpr(dataV), src1=vgpr("ValuC+%u"%(newSumIdxV)), \
                comment="sum*alpha + C*beta"))
          else:
            pass # add will have been done previously
        else: # HPA
          newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
          # dataV+0 = new c = old c*beta + rC
          # src0 = beta = f32 = opsel 00
          # src1 = dataV = f16.lo = opsel 10 or 11 depending on even/odd
          # src2 = sumIdxV = f32 = opsel 00
          dataCExternal = ss.elementData[elementIdx] + vi//2
          hi16 = (vi + gwvw*vc0) % 2
          module.add(self.parentWriter.states.mixinst(dst=vgpr("ValuC+%u"%newSumIdxV), src0=sgpr("Beta"), \
              src1=vgpr(dataCExternal), src2=vgpr("ValuC+%u"%newSumIdxV), \
              vop3=VOP3PModifiers(op_sel=[0,hi16,0], op_sel_hi=[0,1,0]),
              comment="//C*=beta"))

      elif kernel["ProblemType"]["DestDataType"].isBFloat16():
        if kernel["ProblemType"]["HighPrecisionAccumulate"]:
          # dataV+0 = new c = old c*beta + rC
          # src0 = beta = f32 = opsel 00
          # src1 = dataV = f16.lo = opsel 10 or 11 depending on even/odd
          # src2 = sumIdxV = f32 = opsel 00
          dataCExternal = ss.elementData[elementIdx] + vi//2
          module.add(VCvtBF16toFP32(dst=vgpr(tmpVgpr), src=vgpr(dataCExternal), vgprMask=vgpr(cvtVgprStruct.vgprBf16Mask), vi=(vi)))
          newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
          module.add(VMacF32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(tmpVgpr), src1=sgpr("Beta"), \
              comment="finalSum = sum*alpha + C*beta"))
      elif kernel["ProblemType"]["DestDataType"].isSingle():
        newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
        module.add(VMacF32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(dataV+0), src1=sgpr("Beta"), \
            comment="finalSum = sum*alpha + C*beta"))

      elif kernel["ProblemType"]["DestDataType"].isInt8():
        if kernel["ProblemType"]["HighPrecisionAccumulate"]:
          dataCExternal   = ss.elementData[elementIdx] + (vi // 4)
          byteIdx       = vi %  4
          if (vi%4) != 3:
            module.add(VMovB32(dst=vgpr(tmpVgpr+1), src=hex(byteIdx * 8), comment="value = %u"%(byteIdx * 8)))
            module.add(VBfeI32(dst=vgpr(tmpVgpr), src0=vgpr(dataCExternal), src1=vgpr(tmpVgpr+1), src2=8, comment="int8 to int32"))
          else:
            module.add(VAShiftRightI32(dst=vgpr(tmpVgpr), shiftHex=24, src=vgpr(dataCExternal), comment="int8 to int32"))

          newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
          if kernel["ProblemType"]["ComputeDataType"].isSingle():
            module.add(VCvtI32toF32(dst=vgpr(tmpVgpr), src=vgpr(tmpVgpr), comment="convert to fp32" ))
            module.add(VMacF32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(tmpVgpr), src1=sgpr("Beta"), \
                               comment="finalSum = sum*alpha + C*beta"))
          else:
            module.add(VMulLOU32(dst=vgpr(tmpVgpr), src0=sgpr("Beta"), src1=vgpr(tmpVgpr), comment="C = C*beta"))
            module.add(VAddU32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(tmpVgpr), src1=vgpr("ValuC+%u"%newSumIdxV), comment="finalSum = sum*alpha + C*beta"))

      elif kernel["ProblemType"]["DestDataType"].isInt32():
        newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
        if kernel["ProblemType"]["ComputeDataType"].isSingle():
          module.add(VCvtI32toF32(dst=vgpr(dataV+0), src=vgpr(dataV+0), comment="convert to fp32" ))
          module.add(VMacF32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(dataV+0), src1=sgpr("Beta"), comment="finalSum = sum*alpha + C*beta"))
        else:
          # assume we will need to replace v_mac_f32 with v_add_u32 and s_mul_lo_i32
          # v_mad_i32_i24
          # module.add(VMadI32I24(dst=vgpr("ValuC+%u"%sumIdxV), src0=vgpr(dataV+0), src1=sgpr("Beta"), src2=vgpr("ValuC+%u"%sumIdxV), \
          #     comment="finalSum = sum*alpha + C*beta"))
          module.add(VMulLOU32(dst=vgpr(dataV+0), src0=sgpr("Beta"), src1=vgpr(dataV+0), comment="C = C*beta"))
          module.add(VAddU32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(dataV+0), src1=vgpr("ValuC+%u"%newSumIdxV), comment="finalSum = sum*alpha + C*beta"))

      elif kernel["ProblemType"]["DestDataType"].isDouble():
        newSumIdxV = sumIdxV * 2 - self.parentWriter.states.c.startVgprValu
        # dataV+0 = new c = old c*beta
        module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdxV),2), src0=vgpr(dataV+0,2), src1=sgpr("Beta",2), src2=vgpr("ValuC+%u"%(newSumIdxV),2), \
            comment="finalSum = sum*alpha + C*beta"))

      # single precision complex
      elif kernel["ProblemType"]["DestDataType"].isSingleComplex():
        newSumIdxV = sumIdxV * 2 - self.parentWriter.states.c.startVgprValu
        module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdxV)), src0=vgpr(dataV+0), src1=sgpr("Beta"), comment="finalSum Cr += old Cr * Br"))
        module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdxV)), src0=vgpr(dataV+1), src1=sgpr("Beta+1").getMinus(), comment="finalSum Cr += old Ci * -Bi"))
        module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdxV+1)), src0=vgpr(dataV+1), src1=sgpr("Beta"), comment="finalSum Ci += old Ci * Br"))
        module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdxV+1)), src0=vgpr(dataV+0), src1=sgpr("Beta+1"), comment="finalSum Ci += old Cr * Bi"))

      elif kernel["ProblemType"]["DestDataType"].isLowPrecisionComplex():
        # Extract imag before converting the packed C dword in place to real.
        # Use one dedicated scratch VGPR sequentially for every vector element.
        packedC = ss.elementData[elementIdx] + vi
        imagC = self.tmpVgpr + self.tmpVgprSize - 1
        if kernel["ProblemType"]["DestDataType"].isComplexHalf():
          module.add(ECvtF16toF32(dst=vgpr(imagC), src=vgpr(packedC),
                                  sel=HighBitSel.HIGH, comment="unpack C.imag"))
          module.add(ECvtF16toF32(dst=vgpr(packedC), src=vgpr(packedC),
                                  sel=HighBitSel.LOW, comment="unpack C.real"))
        else:
          module.add(VAndB32(dst=vgpr(imagC), src0=vgpr(packedC), src1=0xffff0000,
                             comment="unpack bf16 C.imag"))
          module.add(VLShiftLeftB32(dst=vgpr(packedC), shiftHex=16, src=vgpr(packedC),
                                    comment="unpack bf16 C.real"))
        newSumIdxV = sumIdxV * 2 - self.parentWriter.states.c.startVgprValu
        realDst = vgpr("ValuC+%u" % newSumIdxV)
        imagDst = vgpr("ValuC+%u" % (newSumIdxV + 1))
        module.add(VMacF32(dst=realDst, src0=vgpr(packedC), src1=sgpr("Beta"),
                           comment="Cr += old Cr * beta.real"))
        module.add(VMacF32(dst=realDst, src0=vgpr(imagC), src1=sgpr("Beta+1").getMinus(),
                           comment="Cr -= old Ci * beta.imag"))
        module.add(VMacF32(dst=imagDst, src0=vgpr(imagC), src1=sgpr("Beta"),
                           comment="Ci += old Ci * beta.real"))
        module.add(VMacF32(dst=imagDst, src0=vgpr(packedC), src1=sgpr("Beta+1"),
                           comment="Ci += old Cr * beta.imag"))

      # double precision complex
      elif kernel["ProblemType"]["DestDataType"].isDoubleComplex():
        newSumIdxV = sumIdxV * 4 - self.parentWriter.states.c.startVgprValu
        module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdxV+0),2), src0=vgpr(dataV+0,2), src1=sgpr("Beta+0",2), src2=vgpr("ValuC+%u"%(newSumIdxV+0),2), comment="c.real += a.real * b.real"))
        module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdxV+0),2), src0=vgpr(dataV+2,2), src1=sgpr("Beta+2",2).getMinus(), src2=vgpr("ValuC+%u"%(newSumIdxV+0),2), comment="c.real -= a.imag * b.imag"))
        module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdxV+2),2), src0=vgpr(dataV+0,2), src1=sgpr("Beta+2",2), src2=vgpr("ValuC+%u"%(newSumIdxV+2),2), comment="c.imag += a.real * b.imag"))
        module.add(VFmaF64(dst=vgpr("ValuC+%u"%(newSumIdxV+2),2), src0=vgpr(dataV+2,2), src1=sgpr("Beta+0",2), src2=vgpr("ValuC+%u"%(newSumIdxV+2),2), comment="c.imag += a.imag * b.real"))

      # float8 precision
      elif kernel["ProblemType"]["DestDataType"].isAnyFloat8():
        if kernel["ProblemType"]["HighPrecisionAccumulate"]:
          dataCExternal   = ss.elementData[elementIdx] + (vi // 4)
          newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
          # Generate single f32 code if edge is detected.
          isPK = False
          if ((vi + 1) == self.gwvw) and ((self.gwvw % 2) == 1):
            module.add(ECvtFP8toF32(dst=vgpr(tmpVgpr), src=vgpr(dataCExternal),
                                    hiByte=(self.gwvw != 1),
                                    byteSelSyntax=(self.amdClangVersion.major >= 19)))
          # Original packed route
          elif vi%2 == 1:
            continue
          else:
            isPK = True
            module.add(ECvtPkFP8toF32(dst=vgpr(tmpVgpr, 2), src=vgpr(dataCExternal), sel=HighBitSel.LOW if vi%4 == 0 else HighBitSel.HIGH))
          module.add(SNop(waitState=0))
          if kernel["ProblemType"]["ComputeDataType"].isSingle():
            module.add(VMacF32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(tmpVgpr), src1=sgpr("Beta"), comment="finalSum = sum*alpha + C*beta"))
            if isPK:
              module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdxV+1)), src0=vgpr(tmpVgpr+1), src1=sgpr("Beta"), comment="finalSum = sum*alpha + C*beta (PK)"))
      # bfloat8 precision
      elif kernel["ProblemType"]["DestDataType"].isAnyBFloat8():
        if kernel["ProblemType"]["HighPrecisionAccumulate"]:
          dataCExternal   = ss.elementData[elementIdx] + (vi // 4)
          newSumIdxV = sumIdxV - self.parentWriter.states.c.startVgprValu
          # Generate single f32 code if edge is detected.
          isPK = False
          if ((vi + 1) == self.gwvw) and ((self.gwvw % 2) == 1):
            module.add(ECvtBF8toF32(dst=vgpr(tmpVgpr), src=vgpr(dataCExternal),
                                    hiByte=(self.gwvw != 1),
                                    byteSelSyntax=(self.amdClangVersion.major >= 19)))
          # Original packed route
          elif vi%2 == 1:
            continue
          else:
            isPK = True
            module.add(ECvtPkBF8toF32(dst=vgpr(tmpVgpr, 2), src=vgpr(dataCExternal), sel=HighBitSel.LOW if vi%4 == 0 else HighBitSel.HIGH))
          module.add(SNop(waitState=0))
          if kernel["ProblemType"]["ComputeDataType"].isSingle():
            module.add(VMacF32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(tmpVgpr), src1=sgpr("Beta"), comment="finalSum = sum*alpha + C*beta"))
            if isPK:
              module.add(VMacF32(dst=vgpr("ValuC+%u"%(newSumIdxV+1)), src0=vgpr(tmpVgpr+1), src1=sgpr("Beta"), comment="finalSum = sum*alpha + C*beta (PK)"))
    return module

def copyData(computeDataType, elementSumIdx, gwvw, vgprStart, direction=0):
  module = Module("Copy Data")
  vi = 0
  while vi < gwvw:
    sumIdxV = elementSumIdx + vi
    if computeDataType.isHalf() or computeDataType.isBFloat16():
      if (sumIdxV % 2 != 0):
        vi += 1
        continue
      vgprIdx = elementSumIdx + vi // 2
      if (vi + 1 < gwvw) and ((vgprStart + (vi // 2)) % 2 == 0) and (vgprIdx % 2 == 0):
        module.add(VMovB64(dst=vgpr(vgprStart + (vi // 2), 2), src=vgpr(vgprIdx, 2)))
        vi += 2
      else:
        module.add(VMovB32(dst=vgpr(vgprStart + (vi // 2)), src=vgpr(vgprIdx)))
        vi += 1
    elif computeDataType.isSingle() or computeDataType.isInt32():
      vgprIdx = sumIdxV
      if (vi + 1 < gwvw) and ((vgprStart + vi) % 2 == 0) and (vgprIdx % 2 == 0):
        module.add(VMovB64(dst=vgpr(vgprStart + vi, 2), src=vgpr(vgprIdx, 2)))
        vi += 2
      else:
        module.add(VMovB32(dst=vgpr(vgprStart + vi), src=vgpr(vgprIdx)))
        vi += 1
    elif computeDataType.isDouble():
      vgprIdx = elementSumIdx + vi * 2
      module.add(VMovB64(dst=vgpr(vgprStart + vi * 2, 2), src=vgpr(vgprIdx, 2)))
      vi += 1
    else:
      assert 0

  if direction == 1:
    for i in module.items():
      srcs = i.srcs
      tmp = srcs[0]
      srcs[0] = i.dst
      i.dst = tmp
      i.srcs = srcs
  return module

def convertData(gwvw, elementSumIdx, cvtType: CvtType, roundType: RoundType = RoundType.ROUND_UP, inputPrefix="", prefixOffset=0):
  module = Module("ConvertData")
  for vi in range(0, gwvw):
    sumIdxV = elementSumIdx + vi
    formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)
    if cvtType == CvtType.CVT_F32_to_I32:
        if roundType == RoundType.ROUND_TO_NEAREST_EVEN:
          module.add(VRndneF32(dst=vgpr(formatVgpr), src=vgpr(formatVgpr), comment=" round to even"))
        module.add(VCvtF32toI32(dst=vgpr(formatVgpr), src=vgpr(formatVgpr), comment=" convert fp32 to i32"))
    elif cvtType == CvtType.CVT_I32_to_F32:
        module.add(VCvtI32toF32(dst=vgpr(formatVgpr), src=vgpr(formatVgpr), comment=" convert to fp32"))
    else:
      #TODO add other convert types here.
      assert 0
  return module
