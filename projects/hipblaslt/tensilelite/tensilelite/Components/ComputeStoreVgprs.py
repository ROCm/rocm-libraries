################################################################################
#
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

from rocisa.code import Module
from rocisa.container import ContinuousRegister, vgpr, sgpr
from rocisa.instruction import SMulI32, VAddLShiftLeftU32, VAddU32, VAndB32, VMovB32, VMulLOU32
from rocisa.functions import vectorStaticRemainder, vectorStaticDivideAndRemainder, vectorStaticDivide, vectorStaticMultiply

from ..Component import ComputeStoreVgprs
from .Subtile.SubtileLsu import emitLsuGroupId, lsuStoreSliceCols
from ..Common import DataDirection, log2
from ..ExecutionPolicy import isPersistent

from .Subtile.SubtileScaleEmit import modTileDim

class ComputeStoreVgprsVALU(ComputeStoreVgprs):
    kernel = {"EnableMatrixInstruction": False,
              "SourceSwap": False}

    """
    computeStoreVgprs
    Compute workitem/TT offsets in VGPRS
    and coord0/coord1
    tid0Scale specifies the number of output elements in 0/coalesced dim
    that should be written by each work-item in each batch element.
    """
    def __call__(self, writer, kernel, divisor, tid0Scale, tid1Scale):

        module = Module("ComputeStoreVgprsVALU")

        # tmpS0 = writer.getTmpSgpr(3).idx()
        # tmpS1 = tmpS0+1
        # wgMT1 = tmpS0+2

        wg0="WorkGroup0"
        wg1="WorkGroup1"

        # tid0, tid1: element offsets from the start of macroTile in 0 and 1 direction
        # These will live for entire GlobalWrite loop - allocate before tmps
        # to avoid fragmentation
        tid0 = writer.vgprPool.checkOut(1, "tid0")
        tid1 = writer.vgprPool.checkOut(1, "tid1")

        packedC1 = kernel["PackedC1IndicesX"]

        if kernel["BufferStore"]:
            writer.vgprs.cinRowPtr  = writer.vgprPool.checkOut(1, "cinRowPtr")
            writer.vgprs.coutRowPtrD = writer.vgprPool.checkOut(1, "coutRowPtrD")

        with writer.allocTmpSgpr(3, tag="ComputeStoreVgprsVALU_tmpSgprInfo") as tmpSgprInfo:
            tmpS0 = tmpSgprInfo.idx
            tmpS1 = tmpS0+1
            wgMT1 = tmpS0+2
            tmpVgpr = writer.vgprPool.checkOutAligned(2,2, tag="ComputeStoreVgprsVALU_tmpVgpr")
            tmpVgprRes = ContinuousRegister(tmpVgpr, 2)
            # dot2: consecutive NumWaveSplitK threads compute the same element, divide it first before computing tile indices
            if kernel["NumWaveSplitK"] > 1:
                newSerial = writer.vgprPool.checkOut(1, "newSerial")
                module.add(vectorStaticDivide(newSerial, "Serial", kernel["NumWaveSplitK"], tmpVgprRes, comment="Divided by NumWaveSplitK"))
                module.add(vectorStaticDivideAndRemainder(tid1, tid0, newSerial, divisor, tmpVgprRes))
                writer.vgprPool.checkIn(newSerial)
            else:
                module.add(vectorStaticDivideAndRemainder(tid1, tid0, "Serial", divisor, tmpVgprRes))

            writer.vgprPool.checkIn(tmpVgpr)
            tmpS1Res = ContinuousRegister(tmpS1, 1)
            module.add(vectorStaticMultiply(vgpr(tid0), vgpr(tid0), tid0Scale, tmpS1Res))
            if tid1Scale != 1:
                module.add(vectorStaticMultiply(vgpr(tid1), vgpr(tid1), tid1Scale, tmpS1Res))

            if kernel["BufferStore"]:
                # compute rowStart- this is just tid1 scaled by appropriate stride.
                # rowPtr is offset from the beginning of the tile/SRD not the tensor base
                # when incremented, it moves in units of (col) Stride to get to a new row
                # it is used for address computation, not element range detection.
                # rowPtr is in the element space and must be scaled by bpe if bytes are required.
                # Do this before code below which overwries the tid1:
                # TODO-packed
                # Eventually need to modify if supporting packed coord1, to start just assert if that case is detected
                #--
                strideC1 = "StrideC%s" % (writer.states.indexChars[packedC1[0]])
                module.add(VMulLOU32(dst=vgpr(writer.vgprs.cinRowPtr), src0=vgpr(tid1), src1=sgpr(strideC1), comment="rowStart vgpr"))
                strideD1 = "StrideD%s" % (writer.states.indexChars[packedC1[0]])
                module.add(VMulLOU32(dst=vgpr(writer.vgprs.coutRowPtrD), src0=vgpr(tid1), src1=sgpr(strideD1), comment="rowStart vgpr"))
                module.addSpaceLine()

            # Compute coord0 and coord1
            # These are element offsets from the beginning of the tensor.
            # These are 'flattened' meaning they span packed tensor dims.
            # They need to be preserved so can use in comparisons against
            # product-of-packed sizes to determine OOB cases. (for Edge tiles only)
            module.add(SMulI32(dst=sgpr(tmpS0), src0=hex(kernel["MacroTile0"]), src1=sgpr(wg0), comment="%s = wg0*MT0"%sgpr(tmpS0)))

            # coord = tid*VW + workgroup offset
            module.add(VAddU32(dst=vgpr(tid0), src0=sgpr(tmpS0), src1=vgpr(tid0), comment="coord0 = tid0*VW + wg0*MT0"))
            module.add(SMulI32(dst=sgpr(wgMT1), src0=hex(kernel["MacroTile1"]), src1=sgpr(wg1), comment="<- wg1*MT1"))
            module.add(VAddU32(dst=vgpr(tid1), src0=sgpr(wgMT1), src1=vgpr(tid1), comment="coord1 = tid1*VW + wg1*MT1"))

            if len(packedC1) > 1:
                module.add(writer.extractPackedCoord1ToRowStart(kernel, packedC1, tid1, 'D'))

            writer.vgprs.coord0 = tid0
            writer.vgprs.coord1 = tid1

        return module

class ComputeStoreVgprsMFMA(ComputeStoreVgprs):
    kernel = {"EnableMatrixInstruction": True,
              "SourceSwap": False}

    """
    computeStoreVgprs
    Compute workitem/TT offsets in VGPRS
    and coord0/coord1
    tid0Scale specifies the number of output elements in 0/coalesced dim
    that should be written by each work-item in each batch element.
    """
    def __call__(self, writer, kernel):

        # writer.coord0
        # writer.coord1
        # writer.vgprs.cinRowPtr  : C buffer coulmn offset
        # writer.vgprs.coutRowPtrD : D buffer coulmn offset

        # PLSIN numIter<PGR recompute: the persistent coord/rowPtr VGPRs were already
        # checked out by the NGLL init-hoist and are still live; reuse them as the
        # recompute targets (zero extra registers) instead of allocating a fresh set.
        # The downstream fused store body reads these same fixed VGPRs regardless of
        # which runtime arm (hoist vs recompute) produced them.
        reuse = writer.states.subtileRecomputeCoords
        # alloc resources
        if reuse:
            tid0 = writer.vgprs.coord0
            tid1 = writer.vgprs.coord1
        else:
            tid0 = writer.vgprPool.checkOut(1, "coord0")
            tid1 = writer.vgprPool.checkOut(1, "coord1")
            if kernel["BufferStore"]:
                writer.vgprs.cinRowPtr   = writer.vgprPool.checkOut(1, "cinRowPtr")
                writer.vgprs.coutRowPtrD = writer.vgprPool.checkOut(1, "coutRowPtrD")
                if kernel["ProblemType"]["UseE"]:
                    writer.vgprs.coutRowPtrE = writer.vgprPool.checkOut(1, "coutRowPtrE")
                if writer.states.useBias == DataDirection.WRITE and (not kernel["WorkGroupReduction"]) and kernel["ProblemType"]["BiasSrc"] == "D":
                    writer.vgprs.coutRowPtrBias = writer.vgprPool.checkOut(1, "coutRowPtrBias")
                if writer.states.useGateResidual:
                    writer.vgprs.coutRowPtrGate = writer.vgprPool.checkOut(1, "coutRowPtrGate")
            # The classic LocalSplitU store gives each group a different slice
            # of the output, so it keeps the in-tile coordinates apart from the
            # store coordinates and adds the group's offset back later.  The
            # subtile path reduces to one whole tile before storing instead
            # (Subtile/SubtileLsu.emitLsuTileReduction), so its store is the
            # unsplit store and wants the unsplit coordinates.
            if kernel["LocalSplitU"] > 1 and not kernel["UseSubtileImpl"]:
                writer.vgprs.coord0InMT = writer.vgprPool.checkOut(1, "coord0InMT")
                writer.vgprs.coord1InMT = writer.vgprPool.checkOut(1, "coord1InMT")
            else:
                writer.vgprs.coord0InMT = tid0
                writer.vgprs.coord1InMT = tid1
        lsuTid0 = writer.vgprs.coord0InMT
        lsuTid1 = writer.vgprs.coord1InMT

        storeVWA = kernel["VectorWidthA"]
        wave_id = writer.vgprPool.checkOut(1, "tmpWaveID")

        tmpVgpr0 = writer.vgprPool.checkOut(1,"tmpVgpr0")
        tmpVgpr1 = writer.vgprPool.checkOutAligned(2,2,"tmpVgpr1")
        tmpVgpr0Res = ContinuousRegister(tmpVgpr0, 1)
        tmpVgpr1Res = ContinuousRegister(tmpVgpr1, 2)
        dummy    = writer.vgprPool.checkOut(1,"dummy")

        with writer.allocTmpSgpr(1, tag="ComputeStoreVgprsMFMA_tmpSgprInfo") as tmpSgprInfo:
            tmpSgpr = tmpSgprInfo.idx

            # constant
            MIBShape0 = kernel["MatrixInstM"] * kernel["MatrixInstBM"]
            MIBShape1 = kernel["MatrixInstN"] * kernel["MatrixInstBN"]

            matrixInstT = min(kernel["MatrixInstM"], kernel["MatrixInstN"])
            matrixInstM = kernel["MatrixInstM"] * kernel["MatrixInstBM"] if (kernel["MatrixInstM"] == 4) else matrixInstT
            matrixInstN = kernel["MatrixInstN"] * kernel["MatrixInstBN"] if (kernel["MatrixInstN"] == 4) else matrixInstT

            module = Module("ComputeStoreVgprsMFMA")

            # coord 1 : wave part
            module.add(vectorStaticDivide(wave_id, "Serial", writer.states.kernel["WavefrontSize"], tmpVgpr1Res))
            if kernel.get("_WaveTileContiguousB"):
                module.add(vectorStaticRemainder(dummy, tmpVgpr0, wave_id, kernel["MIWaveGroup"][1], tmpVgpr1Res, tmpSgprInfo))
            else:
                module.add(vectorStaticDivide(tmpVgpr0, wave_id, kernel["MIWaveGroup"][0], tmpVgpr1Res))
            if kernel["LocalSplitU"] > 1:
                module.add(vectorStaticRemainder(dummy, tmpVgpr0, tmpVgpr0, kernel["MIWaveGroup"][1], tmpVgpr1Res, tmpSgprInfo))
            # Subtile kernels: each wave owns a contiguous block of MIWaveTile[1]*MIBShape1 cols.
            waveBlockCols = MIBShape1 * kernel["MIWaveTile"][1] if kernel.get("UseSubtileImpl") or kernel.get("_WaveTileContiguousB") else MIBShape1
            if modTileDim(writer, 1) is not None:
                # "modtile" ownership: a wave's pair part starts at tile wave*(n-1);
                # the SrdC/SrdD cursor steps onto its mod tile (incrementToNextRow).
                waveBlockCols = MIBShape1 * (kernel["MIWaveTile"][1] - 1)
            module.add(vectorStaticMultiply(vgpr(tid1), vgpr(tmpVgpr0), waveBlockCols, tmpSgprInfo, "wave coordination offset 1"))

            # Subtile LocalSplitU with a split store: the groups divide their
            # wave's columns between them, so a group starts that far into the
            # block.  This has to land before the row pointers below are
            # derived from coord 1, or they would address another group's rows.
            sliceCols = lsuStoreSliceCols(kernel) if kernel.get("UseSubtileImpl") else 0
            if sliceCols:
                groupId = writer.vgprPool.checkOut(1, "lsuStoreGroupId")
                emitLsuGroupId(writer, kernel, module, groupId)
                module.add(vectorStaticMultiply(vgpr(groupId), vgpr(groupId), sliceCols, tmpSgprInfo, "LSU: %u cols per group's slice" % sliceCols))
                module.add(VAddU32(dst=vgpr(tid1), src0=vgpr(tid1), src1=vgpr(groupId), comment="LSU: this group's slice of the wave's columns"))
                writer.vgprPool.checkIn(groupId)

            # coord 1 : thread part
            module.add(vectorStaticRemainder(dummy, tmpVgpr0, "Serial", matrixInstN, tmpVgpr1Res, tmpSgprInfo))
            if kernel.get("_WaveTileContiguousB"):
                module.add(vectorStaticMultiply(vgpr(tmpVgpr0), vgpr(tmpVgpr0), kernel["VectorWidthB"], tmpSgprInfo))
                module.add(VAddU32(dst=vgpr(lsuTid1), src0=vgpr(tmpVgpr0), src1=vgpr(tid1), comment="wave column base + lane columns"))
            else:
                module.add(VAddLShiftLeftU32(dst=vgpr(lsuTid1), src0=vgpr(tmpVgpr0), src1=vgpr(tid1), shiftHex=log2(kernel["VectorWidthB"]), comment="coordination 1 = vwB *(wave_id1 + tid1)"))

            # coord 1 : offset part
            if kernel["BufferStore"]:
                packedC1 = kernel["PackedC1IndicesX"]
                strideC1 = "StrideC%s" % (writer.states.indexChars[packedC1[0]])
                strideD1 = "StrideD%s" % (writer.states.indexChars[packedC1[0]])
                module.add(VMulLOU32(dst=vgpr(writer.vgprs.cinRowPtr), src0=vgpr(lsuTid1), src1=sgpr(strideC1), comment=" offset 1"))
                module.add(VMulLOU32(dst=vgpr(writer.vgprs.coutRowPtrD), src0=vgpr(lsuTid1), src1=sgpr(strideD1), comment=" offset 1"))
                if kernel["ProblemType"]["UseE"] and ((kernel["GlobalSplitU"] == 1 or kernel["GlobalSplitU"] == -1) or isPersistent(kernel)):
                    module.add(VMovB32(dst=vgpr(writer.vgprs.coutRowPtrE), src=vgpr(lsuTid1), comment=" save offset 1 for E"))
                if writer.vgprs.coutRowPtrGate != -1:
                    module.add(VMovB32(dst=vgpr(writer.vgprs.coutRowPtrGate), src=vgpr(lsuTid1), comment=" save offset 1 for Gate"))
                if writer.vgprs.coutRowPtrBias != -1:
                    index = packedC1[0] - 1
                    strideW1 = "Size%s" % "I" if index == 0 else ("J" if index == 1 else (writer.states.indexChars[index]))
                    module.add(VMulLOU32(dst=vgpr(writer.vgprs.coutRowPtrBias), src0=vgpr(lsuTid1), src1=sgpr(strideW1), comment=" offset 1"))

            # coord 0 : wave part
            if kernel.get("_WaveTileContiguousB"):
                module.add(vectorStaticDivide(tmpVgpr0, wave_id, kernel["MIWaveGroup"][1], tmpVgpr1Res))
            else:
                module.add(vectorStaticRemainder(dummy, tmpVgpr0, wave_id, kernel["MIWaveGroup"][0], tmpVgpr1Res, tmpSgprInfo))
            # Contiguous wave tiles own a block of MIWaveTile[0]*MIBShape0 rows.
            # wave_id0 * MIWaveTile[0] * MIBShape0 gives the start row of wave's block.
            waveBlockRows = (MIBShape0 * kernel["MIWaveTile"][0]
                             if kernel.get("UseSubtileImpl") or kernel.get("_WaveTileContiguousA") else MIBShape0)
            if modTileDim(writer, 0) is not None:
                # "modtile" ownership: a wave's pair part starts at tile wave*(n-1);
                # its mod tile is addressed separately (the single-tile store of the
                # 16-bit destinations, GlobalWriteBatchWriter._addStoreSlot / _readCSlot otherwise).
                waveBlockRows = MIBShape0 * (kernel["MIWaveTile"][0] - 1)
            module.add(vectorStaticMultiply(vgpr(tmpVgpr0), vgpr(tmpVgpr0), waveBlockRows, tmpSgprInfo, "wave coordination offset 0"))

            # coord 0 : thread part
            # v_wmma_f64_16x16x4_f64 (MI430): C/D[m,n] = 32*(m%8)+16*(m/8)+n.
            # Thread half (t/matrixInstN in {0,1}) selects m-rows 0..7 vs 8..15, so
            # the per-thread contribution to coord0 is (t/matrixInstN) * (MatrixInstM/2)
            # instead of the usual (t/matrixInstN) * MIOutputVectorWidth.
            isWmmaF64 = writer.states.asmCaps.get("HasWMMA_V3_f64", False) and \
                        kernel["ProblemType"]["DataType"].isDouble()
            threadCoord0Step = kernel["MatrixInstM"] // 2 if isWmmaF64 else kernel["MIOutputVectorWidth"]
            module.add(vectorStaticRemainder(dummy, tid0, "Serial", writer.states.kernel["WavefrontSize"], tmpVgpr1Res, tmpSgprInfo))
            module.add(vectorStaticDivide(tid0, tid0, matrixInstN, tmpVgpr1Res))
            module.add(vectorStaticMultiply(vgpr(tid0), vgpr(tid0), threadCoord0Step, tmpSgprInfo, "thread0 * continuous_output"))
            if kernel.get("_WaveTileContiguousA"):
                module.add(vectorStaticMultiply(vgpr(tid0), vgpr(tid0), storeVWA, tmpSgprInfo, "adjacent rows within the wave"))
                module.add(VAddU32(dst=vgpr(lsuTid0), src0=vgpr(tmpVgpr0), src1=vgpr(tid0), comment="wave row base + lane rows"))
            else:
                module.add(VAddLShiftLeftU32(dst=vgpr(lsuTid0), src0=vgpr(tmpVgpr0), src1=vgpr(tid0), shiftHex=log2(storeVWA), comment="coordination 0 = vwA *(wave_id0 + tid0)"))

            wg0="WorkGroup0"
            wg1="WorkGroup1"

            # macro tile 0 part
            module.add(SMulI32(dst=sgpr(tmpSgpr), src0=kernel["MacroTile0"], src1=sgpr(wg0), comment="wgp0 * MT0"))
            module.add(VAddU32(dst=vgpr(tid0), src0=sgpr(tmpSgpr), src1=vgpr(lsuTid0), comment="coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0"))

            # macro tile 1 part
            module.add(SMulI32(dst=sgpr(tmpSgpr), src0=kernel["MacroTile1"], src1=sgpr(wg1), comment="wgp1 * MT1"))
            module.add(VAddU32(dst=vgpr(tid1), src0=sgpr(tmpSgpr), src1=vgpr(lsuTid1), comment="coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1"))

        # release resource
        writer.vgprPool.checkIn(dummy)
        writer.vgprPool.checkIn(tmpVgpr1)
        writer.vgprPool.checkIn(tmpVgpr0)
        writer.vgprPool.checkIn(wave_id)

        # StoreRemap: calculate
        # 1. local read address
        # 2. local write address
        # 3. global write coord0 and coord1
        if kernel["StoreRemapVectorWidth"]:
            module.add(writer.storeRemapComputeStoreVgprs(kernel))

        # On reuse, tid0/tid1 already ARE writer.vgprs.coord0/coord1 (recompute wrote
        # into the hoisted VGPRs in place), so this is a no-op; keep it unconditional
        # for the normal alloc path.
        writer.vgprs.coord0 = tid0
        writer.vgprs.coord1 = tid1

        return module

class ComputeStoreVgprsMFMASwap(ComputeStoreVgprs):
    kernel = {"EnableMatrixInstruction": True,
              "SourceSwap": True}

    """
    computeStoreVgprs
    Compute workitem/TT offsets in VGPRS
    and coord0/coord1
    tid0Scale specifies the number of output elements in 0/coalesced dim
    that should be written by each work-item in each batch element.
    """
    def __call__(self, writer, kernel):

        # writer.coord0
        # writer.coord1
        # writer.vgprs.cinRowPtr  : C buffer coulmn offset
        # writer.vgprs.coutRowPtrD : D buffer coulmn offset

        # PLSIN numIter<PGR recompute: reuse the already-live hoisted coord/rowPtr VGPRs
        # as recompute targets (zero extra registers) -- see the MFMA variant note.
        reuse = writer.states.subtileRecomputeCoords
        # alloc resources
        if reuse:
            tid0 = writer.vgprs.coord0
            tid1 = writer.vgprs.coord1
        else:
            tid0 = writer.vgprPool.checkOut(1, "coord0")
            tid1 = writer.vgprPool.checkOut(1, "coord1")
            if kernel["BufferStore"]:
                writer.vgprs.cinRowPtr  = writer.vgprPool.checkOut(1, "cinRowPtr")
                writer.vgprs.coutRowPtrD = writer.vgprPool.checkOut(1, "coutRowPtrD")
                if kernel["ProblemType"]["UseE"]:
                    writer.vgprs.coutRowPtrE = writer.vgprPool.checkOut(1, "coutRowPtrE")
                if writer.states.useBias == DataDirection.WRITE and (not kernel["WorkGroupReduction"]) and kernel["ProblemType"]["BiasSrc"] == "D":
                    writer.vgprs.coutRowPtrBias = writer.vgprPool.checkOut(1, "coutRowPtrBias")
                if writer.states.useGateResidual:
                    writer.vgprs.coutRowPtrGate = writer.vgprPool.checkOut(1, "coutRowPtrGate")
            # The classic LocalSplitU store gives each group a different slice
            # of the output, so it keeps the in-tile coordinates apart from the
            # store coordinates and adds the group's offset back later.  The
            # subtile path reduces to one whole tile before storing instead
            # (Subtile/SubtileLsu.emitLsuTileReduction), so its store is the
            # unsplit store and wants the unsplit coordinates.
            if kernel["LocalSplitU"] > 1 and not kernel["UseSubtileImpl"]:
                writer.vgprs.coord0InMT = writer.vgprPool.checkOut(1, "coord0InMT")
                writer.vgprs.coord1InMT = writer.vgprPool.checkOut(1, "coord1InMT")
            else:
                writer.vgprs.coord0InMT = tid0
                writer.vgprs.coord1InMT = tid1
        lsuTid0 = writer.vgprs.coord0InMT
        lsuTid1 = writer.vgprs.coord1InMT

        wave_id = writer.vgprPool.checkOut(1, "tmpWaveID")

        tmpVgpr0 = writer.vgprPool.checkOut(1,"tmpVgpr0")
        tmpVgpr1 = writer.vgprPool.checkOutAligned(2,2,"tmpVgpr1")
        #lsu_id   = tmpVgpr1
        tmpVgpr1Res = ContinuousRegister(tmpVgpr1, 2)
        dummy    = writer.vgprPool.checkOut(1,"dummy")

        with writer.allocTmpSgpr(1, tag="ComputeStoreVgprsMFMASwap_tmpSgprInfo") as tmpSgprInfo:
            tmpSgpr = tmpSgprInfo.idx

            # constant
            MIBShape0 = kernel["MatrixInstM"] * kernel["MatrixInstBM"]
            MIBShape1 = kernel["MatrixInstN"] * kernel["MatrixInstBN"]

            matrixInstT = min(kernel["MatrixInstM"], kernel["MatrixInstN"])
            matrixInstM = kernel["MatrixInstM"] * kernel["MatrixInstBM"] if (kernel["MatrixInstM"] == 4) else matrixInstT
            matrixInstN = kernel["MatrixInstN"] * kernel["MatrixInstBN"] if (kernel["MatrixInstN"] == 4) else matrixInstT

            module = Module("ComputeStoreVgprsMFMASwap")

            # coord 1 : wave part
            module.add(vectorStaticDivide(wave_id, "Serial", writer.states.kernel["WavefrontSize"], tmpVgpr1Res))
            if kernel.get("_WaveTileContiguousB"):
                module.add(vectorStaticRemainder(dummy, tmpVgpr0, wave_id, kernel["MIWaveGroup"][1], tmpVgpr1Res, tmpSgprInfo))
            else:
                module.add(vectorStaticDivide(tmpVgpr0, wave_id, kernel["MIWaveGroup"][0], tmpVgpr1Res))
            if kernel["LocalSplitU"] > 1:
                module.add(vectorStaticRemainder(dummy, tmpVgpr0, tmpVgpr0, kernel["MIWaveGroup"][1], tmpVgpr1Res, tmpSgprInfo))
            waveCols = MIBShape1 * kernel["MIWaveTile"][1] if kernel.get("_WaveTileContiguousB") else MIBShape1
            module.add(VMulLOU32(dst=vgpr(tmpVgpr0), src0=hex(waveCols), src1=vgpr(tmpVgpr0), comment="wave coordination offset 1"))

            # coord 1 : thread part
            module.add(vectorStaticRemainder(dummy, tid1, "Serial", writer.states.kernel["WavefrontSize"], tmpVgpr1Res, tmpSgprInfo))
            module.add(vectorStaticDivide(tid1, tid1, matrixInstM, tmpVgpr1Res))
            module.add(vectorStaticMultiply(vgpr(tid1), vgpr(tid1), kernel["MIOutputVectorWidth"], tmpSgprInfo, "thread0 * continuous_output"))
            if kernel.get("_WaveTileContiguousB"):
                module.add(vectorStaticMultiply(vgpr(tid1), vgpr(tid1), kernel["VectorWidthB"], tmpSgprInfo))
                module.add(VAddU32(dst=vgpr(lsuTid1), src0=vgpr(tmpVgpr0), src1=vgpr(tid1), comment="wave column base + lane columns"))
            else:
                module.add(VAddLShiftLeftU32(dst=vgpr(lsuTid1), src0=vgpr(tmpVgpr0), src1=vgpr(tid1), shiftHex=log2(kernel["VectorWidthB"]), comment="coordination 1 = vwB *(wave_id1 + tid1)"))

            # coord 1 : offset part
            if kernel["BufferStore"]:
                packedC1 = kernel["PackedC1IndicesX"]
                strideC1 = "StrideC%s" % (writer.states.indexChars[packedC1[0]])
                strideD1 = "StrideD%s" % (writer.states.indexChars[packedC1[0]])
                module.add(VMulLOU32(dst=vgpr(writer.vgprs.cinRowPtr), src0=vgpr(lsuTid1), src1=sgpr(strideC1), comment=" offset 1"))
                module.add(VMulLOU32(dst=vgpr(writer.vgprs.coutRowPtrD), src0=vgpr(lsuTid1), src1=sgpr(strideD1), comment=" offset 1"))
                if kernel["ProblemType"]["UseE"] and ((kernel["GlobalSplitU"] == 1 or kernel["GlobalSplitU"] == -1) or isPersistent(kernel)):
                    module.add(VMovB32(dst=vgpr(writer.vgprs.coutRowPtrE), src=vgpr(lsuTid1), comment=" save offset 1 for E"))
                if writer.vgprs.coutRowPtrGate != -1:
                    module.add(VMovB32(dst=vgpr(writer.vgprs.coutRowPtrGate), src=vgpr(lsuTid1), comment=" save offset 1 for Gate"))
                if writer.vgprs.coutRowPtrBias != -1:
                    index = packedC1[0] - 1
                    strideW1 = "Size%s" % "I" if index == 0 else ("J" if index == 1 else (writer.states.indexChars[index]))
                    module.add(VMulLOU32(dst=vgpr(writer.vgprs.coutRowPtrBias), src0=vgpr(lsuTid1), src1=sgpr(strideW1), comment=" offset 1"))

            # coord 0 : wave part
            if kernel.get("_WaveTileContiguousB"):
                module.add(vectorStaticDivide(tid0, wave_id, kernel["MIWaveGroup"][1], tmpVgpr1Res))
            else:
                module.add(vectorStaticRemainder(dummy, tid0, wave_id, kernel["MIWaveGroup"][0], tmpVgpr1Res, tmpSgprInfo))
            waveRows = MIBShape0 * kernel["MIWaveTile"][0] if kernel.get("_WaveTileContiguousA") else MIBShape0
            module.add(VMulLOU32(dst=vgpr(tid0), src0=hex(waveRows), src1=vgpr(tid0), comment="wave coordination offset 0"))

            # coord 0 : thread part
            module.add(vectorStaticRemainder(dummy, tmpVgpr0, "Serial", matrixInstM, tmpVgpr1Res, tmpSgprInfo))
            if kernel.get("_WaveTileContiguousA"):
                module.add(VAndB32(dst=vgpr(tmpVgpr0), src0=15, src1=vgpr(tmpVgpr0)))
                module.add(vectorStaticMultiply(vgpr(tmpVgpr0), vgpr(tmpVgpr0), kernel["VectorWidthA"], tmpSgprInfo))
                module.add(VAddU32(dst=vgpr(lsuTid0), src0=vgpr(tmpVgpr0), src1=vgpr(tid0)))
            else:
                module.add(VAddLShiftLeftU32(dst=vgpr(lsuTid0), src0=vgpr(tmpVgpr0), src1=vgpr(tid0), shiftHex=log2(kernel["VectorWidthA"]), comment="coordination 0 = vwA * (wave_id0 + tid0)"))

            wg0="WorkGroup0"
            wg1="WorkGroup1"

            # macro tile 0 part
            module.add(SMulI32(dst=sgpr(tmpSgpr), src0=kernel["MacroTile0"], src1=sgpr(wg0), comment="wgp0 * MT0"))
            module.add(VAddU32(dst=vgpr(tid0), src0=sgpr(tmpSgpr), src1=vgpr(lsuTid0), comment="coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0"))

            # macro tile 1 part
            module.add(SMulI32(dst=sgpr(tmpSgpr), src0=kernel["MacroTile1"], src1=sgpr(wg1), comment="wgp1 * MT1"))
            module.add(VAddU32(dst=vgpr(tid1), src0=sgpr(tmpSgpr), src1=vgpr(lsuTid1), comment="coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1"))

        # release resource
        writer.vgprPool.checkIn(dummy)
        writer.vgprPool.checkIn(tmpVgpr1)
        writer.vgprPool.checkIn(tmpVgpr0)
        writer.vgprPool.checkIn(wave_id)

        # StoreRemap: calculate
        # 1. local read address
        # 2. local write address
        # 3. global write coord0 and coord1
        if kernel["StoreRemapVectorWidth"]:
            module.add(writer.storeRemapComputeStoreVgprs(kernel))

        writer.vgprs.coord0 = tid0
        writer.vgprs.coord1 = tid1

        return module
