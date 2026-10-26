################################################################################
#
# Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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

from rocisa.code import RegSet, Module
from rocisa.container import EXEC, vgpr, sgpr, DSModifiers, ContinuousRegister
from rocisa.enum import HighBitSel, SelectBit
from rocisa.instruction import SBarrier, \
    SMovB32, SSetMask, SWaitCnt, VAddF32, VAddU32, VCmpXEqU32, \
    VDot2F32BF16, VDot2F32F16, VLShiftLeftB32, VMovB32, VCvtBF16toFP32, \
    ECvtF16toF32, ECvtPkFP8toF32, ECvtPkBF8toF32
from rocisa.functions import vectorStaticDivide, vectorStaticRemainder, vectorStaticMultiply
from ..Component import SumUnroll
from ..AsmMemoryHelpers import dsStore
from ..Common import printExit, log2

class SumUnrollMfma(SumUnroll):
    kernel = {"EnableMatrixInstruction": True}

    """
    Sum unroll for reduction
    Use the same pattern as mfma
    """
    def __call__(self):
        assert(0)

    def initSumUnroll(self, writer, kernel):
        imod = Module("initSumUnroll")
        idx = 0
        while idx < writer.states.bias.numVgprValu:
            imod.add(VMovB32(dst=vgpr("ValuSum+%d"%idx), src=0, comment="reset 0"))
            idx += 1

        # Init sum unroll, create pack for dot if needed
        # Unregister is in storeSumLDS
        if kernel["ProblemType"]["DataType"].numRegisters() < 1:
            if kernel["ProblemType"]["DataType"].isHalf():
                writer.defineSgpr("SumUnrollConstOne", 1)
                imod.add(RegSet("s", "sgprSumUnrollConstOne", writer.sgprs["SumUnrollConstOne"]))
                imod.add(SMovB32(dst=sgpr("SumUnrollConstOne"), src=hex(0x3c003c00), comment="packed 1.0"))
            elif kernel["ProblemType"]["DataType"].isBFloat16() and writer.states.asmCaps['v_dot2_f32_bf16']:
                writer.defineSgpr("SumUnrollConstOne", 1)
                imod.add(RegSet("s", "sgprSumUnrollConstOne", writer.sgprs["SumUnrollConstOne"]))
                imod.add(SMovB32(dst=sgpr("SumUnrollConstOne"), src=hex(0x3F803F80), comment="packed 1.0"))
            else:
                assert "[initSumUnroll] Unsupported data type"
        return imod

    def loopSum(self, writer, kernel, tP, u, innerUnroll):
        tc   = tP["tensorChar"]
        imod = Module("SumUnroll%s_I%s" % (tc, innerUnroll))

        m = (u) % (writer.states.numVgprBuffer) # local to use for MACs

        # calculate constant
        numRegistersIn   = kernel["ProblemType"]["MacDataType%s"%tc].numRegisters()
        numMIInput       = kernel["MIInputPerThread%s"%tc]
        vgprPerInput     = int(numMIInput * numRegistersIn)

        if tc == "A":
            waveTile = kernel["MIWaveTile"][0]
            numIterPerCoalescedRead = writer.states.numIterPerCoalescedReadA
            numReadsIterCoalesced = writer.states.numReadsIterCoalescedA
        elif tc == "B":
            waveTile = kernel["MIWaveTile"][1]
            numIterPerCoalescedRead = writer.states.numIterPerCoalescedReadB
            numReadsIterCoalesced = writer.states.numReadsIterCoalescedB
        else:
            printExit("Unsupported tc %s"%tc)
        # here we remap index to where it read for wider local read
        # ex. if we read 2 iteration at a time,
        #   original   : _ds_load_b64  valuA_X0_I0
        #   read 2 iter: _ds_load_b128 valuA_X0_I0 (we read valuA_X0_I0 and valuA_X1_I0)
        # instead of using valuA_X1_I0, we use valuA_X0_I0+2 as mfma input

        vgprBuffer_new = (m//numIterPerCoalescedRead)*numIterPerCoalescedRead
        vgprBuffer_new_offset = m%numIterPerCoalescedRead*kernel["InnerUnroll"]*vgprPerInput

        if kernel["ProblemType"]["MacDataType%s"%tc].isBFloat16():
            hiBitsMaskVgpr = writer.vgprPool.checkOut(1, tag="loopSum_hiBitsMaskVgpr")
            imod.add(VMovB32(dst=vgpr(hiBitsMaskVgpr), src=hex(0xffff0000), comment="mask 0xffff0000 for pack two bfloat16 element to 32bit"))

        for iui in range(0, innerUnroll):
            iui_new = (iui//numReadsIterCoalesced)*numReadsIterCoalesced
            iui_new_offset = iui%numReadsIterCoalesced*vgprPerInput
            for idx in range(0, waveTile):
                new     = idx*vgprPerInput*numReadsIterCoalesced
                # valuStr = "Valu%s_X%u_I%u+%u+%u+%u" % (tc, vgprBuffer_new, iui_new, new, vgprBuffer_new_offset, iui_new_offset)
                valuStr    = "Valu%s_X%u_I%u+%u+%u" % (tc, vgprBuffer_new, iui_new, new, vgprBuffer_new_offset)
                valuSumStr = "ValuSum+%u"%idx
                # If direct ot vgpr, use "G2LA+%u+%u+%u", currently not supported
                if kernel["ProblemType"]["DataType"].isHalf():
                    # FP16 BiasSrcA,B
                    tmpVgpr = writer.vgprPool.checkOut(1, tag="loopSum_tmpVgpr")
                    # First version only supports mfma with K > 1
                    if vgprPerInput > 1 and (vgprPerInput % 2 == 0):
                        for inputIdx in range(0, vgprPerInput):
                            if writer.states.asmCaps['v_dot2_f32_f16']:
                                imod.add(VDot2F32F16(dst=vgpr(valuSumStr), src0=vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx)), src1=sgpr("SumUnrollConstOne"), src2=vgpr(valuSumStr), comment="sum K"))
                            else:
                                imod.add(ECvtF16toF32(dst=vgpr(tmpVgpr), src=vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx)), sel=HighBitSel.LOW))
                                imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr), src1=vgpr(valuSumStr), comment="sum K"))
                                imod.add(ECvtF16toF32(dst=vgpr(tmpVgpr), src=vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx)), sel=HighBitSel.HIGH))
                                imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr), src1=vgpr(valuSumStr), comment="sum K"))
                    else:
                        printExit("Currently unsupported vgprPerInput %u"%vgprPerInput)
                    writer.vgprPool.checkIn(tmpVgpr)
                elif kernel["ProblemType"]["DataType"].isSingle():
                    inputIdx = 0
                    while inputIdx < vgprPerInput:
                        imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx)), src1=vgpr(valuSumStr), comment="sum K"))
                        inputIdx += 1
                elif kernel["ProblemType"]["MacDataType%s"%tc].isBFloat16():
                    # BF16 BiasSrcA,B
                    tmpVgpr = writer.vgprPool.checkOutAligned(2,2, tag="loopSum_tmpVgpr2")
                    if vgprPerInput > 1 and (vgprPerInput % 2 == 0):
                        for inputIdx in range(0, vgprPerInput):
                            if writer.states.asmCaps['v_dot2_f32_bf16']:
                                imod.add(VDot2F32BF16(dst=vgpr(valuSumStr), src0=vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx)), src1=sgpr("SumUnrollConstOne"), src2=vgpr(valuSumStr), comment="sum K"))
                            else:
                                imod.add(VCvtBF16toFP32(dst=vgpr(tmpVgpr), src=vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx)), vgprMask=None, vi=0))
                                imod.add(VCvtBF16toFP32(dst=vgpr(tmpVgpr+1), src=vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx)), vgprMask=vgpr(hiBitsMaskVgpr), vi=1))
                                imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr), src1=vgpr(valuSumStr), comment="sum K"))
                                imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr+1), src1=vgpr(valuSumStr), comment="sum K"))
                    else:
                        printExit("Currently unsupported vgprPerInput %u"%vgprPerInput)
                    writer.vgprPool.checkIn(tmpVgpr)
                elif kernel["ProblemType"]["MacDataType%s"%tc].isAnyFloat8():
                    #FP8
                    tmpVgpr = writer.vgprPool.checkOutAligned(4,2, tag="loopSum_tmpVgpr3")
                    if vgprPerInput > 1 and (vgprPerInput % 2 == 0):
                        for inputIdx in range(0, vgprPerInput):
                            src = vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx))
                            imod.add(ECvtPkFP8toF32(dst=vgpr(tmpVgpr,2), src=src, sel=HighBitSel.LOW, comment="convert to FP32"))
                            imod.add(ECvtPkFP8toF32(dst=vgpr(tmpVgpr+2,2), src=src, sel=HighBitSel.HIGH, comment="convert to FP32"))
                            imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr), src1=vgpr(valuSumStr), comment="sum K"))
                            imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr+1), src1=vgpr(valuSumStr), comment="sum K"))
                            imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr+2), src1=vgpr(valuSumStr), comment="sum K"))
                            imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr+3), src1=vgpr(valuSumStr), comment="sum K"))
                    else:
                        printExit("Currently unsupported vgprPerInput %u"%vgprPerInput)
                    writer.vgprPool.checkIn(tmpVgpr)
                elif kernel["ProblemType"]["MacDataType%s"%tc].isAnyBFloat8():
                    #BF8
                    tmpVgpr = writer.vgprPool.checkOutAligned(4,2, tag="loopSum_tmpVgpr4")
                    if vgprPerInput > 1 and (vgprPerInput % 2 == 0):
                        for inputIdx in range(0, vgprPerInput):
                            src = vgpr("%s+%s"%(valuStr, iui_new_offset + inputIdx))
                            imod.add(ECvtPkBF8toF32(dst=vgpr(tmpVgpr,2), src=src, sel=HighBitSel.LOW, comment="convert to FP32"))
                            imod.add(ECvtPkBF8toF32(dst=vgpr(tmpVgpr+2,2), src=src, sel=HighBitSel.HIGH, comment="convert to FP32"))
                            imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr), src1=vgpr(valuSumStr), comment="sum K"))
                            imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr+1), src1=vgpr(valuSumStr), comment="sum K"))
                            imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr+2), src1=vgpr(valuSumStr), comment="sum K"))
                            imod.add(VAddF32(dst=vgpr(valuSumStr), src0=vgpr(tmpVgpr+3), src1=vgpr(valuSumStr), comment="sum K"))
                    else:
                        printExit("Currently unsupported vgprPerInput %u"%vgprPerInput)
                    writer.vgprPool.checkIn(tmpVgpr)
                else:
                    printExit("Currently unsupported data type")

        if kernel["ProblemType"]["MacDataType%s"%tc].isBFloat16():
            writer.vgprPool.checkIn(hiBitsMaskVgpr)

        return imod

    """
    Store sum to LDS
    Use the same pattern as local read, except the leading dimension is the sum index instead of free indices
    maxKId is calculated to find out the length of the sum index.
    """
    def storeSumLDS(self, writer, kernel, tP):
        imod = Module("StoreSumLDS")
        # The post-loop SGPR release already freed this constant if the
        # partial sums were kept in VGPRs during the LocalSplitU reduction.
        if kernel["ProblemType"]["DataType"].isHalf() and not kernel.get("_BiasSumAfterLSU", False):
            writer.undefineSgpr("SumUnrollConstOne")

        # bias data type
        diasBpe        = int(kernel["ProblemType"]["ComputeDataType"].numBytes())
        # get constant parameter
        tile01         = tP["tile01Idx"]
        waveWidth      = writer.states.kernel["WavefrontSize"]

        wReg    = writer.vgprPool.checkOut(1,"wReg") # quotient
        tReg    = writer.vgprPool.checkOut(1,"tReg") # remainder
        kReg    = writer.vgprPool.checkOut(1,"kReg") # remainder
        tmpVgpr = writer.vgprPool.checkOutAligned(2,2,"tmpVgpr")
        tmpVgprRes = ContinuousRegister(tmpVgpr, 2)
        dummy   = writer.vgprPool.checkOut(1,"dummy")
        # With LocalSplitU, each group of NumThreads / LocalSplitU threads summed
        # its own part of K. A group's partial sums take the K slots after the
        # previous group's, so the layout is computed from the thread's serial
        # within its group.
        lsu = kernel["LocalSplitU"]
        if lsu > 1:
            groupSerial = writer.vgprPool.checkOut(1, "bias group serial")
            lsuReg = writer.vgprPool.checkOut(1, "bias LocalSplitU group")
        serial = groupSerial if lsu > 1 else "Serial"

        # parameter for get each type index
        tile10           = 1 - tile01
        # Must init LraTileProperties in LraTileAssignment
        assert writer.states.lraTileProperties[tile01] and writer.states.lraTileProperties[tile10]

        dividendForKId   = writer.states.lraTileProperties[tile01].dividendForKId
        num1DBlocks      = writer.states.lraTileProperties[tile01].num1DBlocks
        num1DBlocks1     = writer.states.lraTileProperties[tile10].num1DBlocks
        num1DWaves       = writer.states.lraTileProperties[tile01].num1DWaves
        dividedForBlkId  = writer.states.lraTileProperties[tile01].dividedForBlkId
        dividedForBlkId1 = writer.states.lraTileProperties[tile10].dividedForBlkId
        dividedForWaveId = writer.states.lraTileProperties[tile01].dividedForWaveId
        vectorWidth      = writer.states.lraTileProperties[tile01].vectorWidth
        maxKId           = writer.states.lraTileProperties[tile01].maxKId

        strideTile       = maxKId * lsu
        strideBlock      = kernel["MatrixInstM"] * strideTile
        tensor = ("A", "B")[tile01]
        matrixDim = ("M", "N")[tile01]
        contiguous = kernel.get("_WaveTileContiguous" + tensor, False)
        # Only WTCB changes the wave numbering. Both contiguous layouts
        # advance one full wave tile between waves on the contiguous axis.
        fastDim = 1 if kernel.get("_WaveTileContiguousB", False) else 0
        if contiguous:
            strideWave = (kernel["MacroTile%u" % tile01] // num1DWaves) * strideTile
        else:
            strideWave = kernel["MatrixInstM"] * num1DBlocks * strideTile * vectorWidth

        with writer.allocTmpSgpr(1, tag="StoreSumLDS_tmpSgprInfo") as tmpSgprInfo:
            if lsu > 1:
                groupThreads = kernel["NumThreads"] // lsu
                imod.add(vectorStaticRemainder(dummy, groupSerial, "Serial", groupThreads, tmpVgprRes, tmpSgprInfo, \
                    "LocalSplitU: serial in group = tid %% group threads(%u)" % groupThreads))
                imod.add(vectorStaticDivide(lsuReg, "Serial", groupThreads, tmpVgprRes, \
                    "LocalSplitU: group = tid / group threads(%u)" % groupThreads))
            # tile offset
            imod.add(vectorStaticRemainder(dummy, kReg, serial, waveWidth, tmpVgprRes, tmpSgprInfo, \
                "0. thread id in wave: wtid = tid %% wavelength(%u)" % waveWidth))
            imod.add(vectorStaticRemainder(dummy, tReg, kReg, kernel["MatrixInstN"], tmpVgprRes, tmpSgprInfo, \
                "1. N offset: nIdx = wtid %% MI_N(%u)" % kernel["MatrixInstN"]))
            imod.add(vectorStaticMultiply(vgpr(tReg), vgpr(tReg), strideTile, tmpSgprInfo, \
                "1. N offset: nOffset = nIdx * nStride(%u)" % strideTile))
            # block offset
            # Here we calculate the coordinate of the block offset, and remove the duplicated blocks.
            # For example we have block = 2x2, source swap = False:
            # 0 1
            # 2 3
            # For tile01 = 0 we should only use 0, 2. For tile01 = 1 we should only use 0, 1.
            imod.add(vectorStaticDivide(wReg, kReg, dividedForBlkId1, tmpVgprRes, \
                "2-1. block offset: bnIdx = wtid / dividedForBlkId1(%u)" % dividedForBlkId1))
            imod.add(vectorStaticRemainder(dummy, wReg, wReg, num1DBlocks1, tmpVgprRes, tmpSgprInfo, \
                "2-1. block offset: bnIdx = bnIdx %% num1DBlocks1(%u)" % num1DBlocks1))
            imod.add(VCmpXEqU32(dst=EXEC(), src0=vgpr(wReg), src1=0, comment="2-1. True if ans = 0"))
            imod.add(vectorStaticDivide(wReg, kReg, dividedForBlkId, tmpVgprRes, \
                "2. block offset: bnIdx = wtid / dividedForBlkId(%u)" % dividedForBlkId))
            imod.add(vectorStaticRemainder(dummy, wReg, wReg, num1DBlocks, tmpVgprRes, tmpSgprInfo, \
                "2. block offset: bnIdx = bnIdx %% num1DBlocks(%u)" % num1DBlocks))
            imod.add(vectorStaticMultiply(vgpr(wReg), vgpr(wReg), strideBlock, tmpSgprInfo, \
                "2. block offset: bnOffset = bnIdx * strideBlock(%u)" % strideBlock))
            imod.add(VAddU32(dst=vgpr(tReg), src0=vgpr(wReg), src1=vgpr(tReg), \
                comment="3. add N and block offset: bnOffset = block and N offset"))
            imod.add(vectorStaticMultiply(vgpr(tReg), vgpr(tReg), vectorWidth, tmpSgprInfo, \
                "3. apply VectorWidth: bnOffset = bnOffset * vw(%u)" % vectorWidth))
            # unroll offset
            imod.add(vectorStaticDivide(kReg, kReg, dividendForKId, tmpVgprRes, \
                "4. K offset: kIdx = wtid / (MIN(%u) * MIBB(%u))" % (kernel["MatrixInstN"], kernel["MatrixInstB"])))
            imod.add(vectorStaticMultiply(vgpr(kReg), vgpr(kReg), 1, tmpSgprInfo, \
                "4. K offset: lrKOffset = kIdx * mStride(1)"))
            if lsu > 1:
                imod.add(vectorStaticMultiply(vgpr(lsuReg), vgpr(lsuReg), maxKId, tmpSgprInfo, \
                    "4. LocalSplitU K offset: group * maxKId(%u)" % maxKId))
                imod.add(VAddU32(dst=vgpr(kReg), src0=vgpr(lsuReg), src1=vgpr(kReg), \
                    comment="4. K offset += LocalSplitU K offset"))

            imod.add(VAddU32(dst=vgpr(tReg), src0=vgpr(kReg), src1=vgpr(tReg), \
                comment="5. offset in wave: lrOffset = bnOffset + lrKOffset"))
            # wave offset
            if num1DWaves > 1:
                imod.add(vectorStaticDivide(wReg, serial, dividedForWaveId, tmpVgprRes, \
                    "wave coordinate quotient = tid / %u" % dividedForWaveId))
                # Only waves at coordinate zero on the other axis write sums.
                # With WTCB this keeps W0/W2 for A and W0/W1 for B.
                if tile01 == fastDim:
                    imod.add(vectorStaticDivide(dummy, wReg, num1DWaves, tmpVgprRes, \
                        "slow wave coordinate = wave id / %u" % num1DWaves))
                else:
                    imod.add(vectorStaticDivide(dummy, serial, waveWidth, tmpVgprRes, \
                        "wave id = tid / waveWidth(%u)" % waveWidth))
                    imod.add(vectorStaticRemainder(dummy, dummy, dummy, kernel["MIWaveGroup"][fastDim], tmpVgprRes, tmpSgprInfo, \
                        "fast wave coordinate = wave id %% %u" % kernel["MIWaveGroup"][fastDim]))
                imod.add(VCmpXEqU32(dst=EXEC(), src0=vgpr(dummy), src1=0, comment="6-1. True if ans = 0"))
                imod.add(vectorStaticRemainder(dummy, wReg, wReg, num1DWaves, tmpVgprRes, tmpSgprInfo, \
                    "wave coordinate = quotient %% %u" % num1DWaves))
                imod.add(vectorStaticMultiply(vgpr(wReg), vgpr(wReg), strideWave, tmpSgprInfo, \
                    "bias wave offset = wave coordinate * %u" % strideWave))
                imod.add(VAddU32(dst=vgpr(tReg), src0=vgpr(wReg), src1=vgpr(tReg), \
                    comment="7. final local read offset: flrOffset = lrOffset + WOffset"))
            imod.add(VLShiftLeftB32(dst=vgpr(tReg), src=vgpr(tReg), shiftHex=hex(log2(diasBpe)), \
                comment="offset = offset*bpe" ))
        # release register
        writer.vgprPool.checkIn(wReg)
        writer.vgprPool.checkIn(kReg)
        writer.vgprPool.checkIn(tmpVgpr)
        if lsu > 1:
            writer.vgprPool.checkIn(groupSerial)
            writer.vgprPool.checkIn(lsuReg)
        writer.vgprPool.checkIn(dummy)

        # The new writes can reuse LDS that another wave is still reading.
        if kernel["LdsOffsetBias"] == 0 or lsu > 1:
            imod.add(SWaitCnt(dscnt=0, comment="finish LDS reads before storing bias sums"))
            imod.add(SBarrier(comment="wait for all waves before storing bias sums"))

        # Interleaved vectors span all waves on this axis. Contiguous
        # vectors cover only the current wave's rows or columns.
        waveStep = 1 if contiguous else kernel["MIWaveGroup"][tile01]
        vectorStride = (kernel["MatrixInst" + matrixDim] * kernel["MatrixInstB" + matrixDim]
                        * waveStep * kernel["VectorWidth" + tensor])
        numReadPerTileVector = vectorWidth
        numVectorsPerTile    = kernel["MIWaveTile"][tile01] // numReadPerTileVector
        idx = 0
        for vIdx in range(0, numVectorsPerTile):
            for eIdx in range(0, numReadPerTileVector):
                # normal case
                # writeBiasToGlobal reads these from LdsOffsetBias on.
                offset_val = int((eIdx + vIdx * vectorStride) * strideTile * kernel["ProblemType"]["ComputeDataType"].numBytes()) + kernel["LdsOffsetBias"]
                bps = int(kernel["ProblemType"]["ComputeDataType"].numBytes())
                ds  = DSModifiers(offset=offset_val)
                dst = vgpr(tReg)
                vgprStr = "ValuSum+%u"%idx
                numRegs = max(1, bps // 4)
                imod.add(dsStore(bps, dstAddr=dst, src=vgpr(vgprStr, numRegs), ds=ds, comment="local store bias"))
                idx += 1
        # A workgroup barrier does not retire this wave's LDS stores. The
        # bias writer can read another wave's partials (notably BiasSrc=B),
        # so publish only after the stores have completed.
        imod.add(SWaitCnt(dscnt=0, comment="finish bias LDS stores before publication"))
        # tReg
        writer.vgprPool.checkIn(tReg)
        imod.add(SSetMask(dst=EXEC(), src=-1, comment="reset mask" ))
        # For later write in Global Write Batch
        return imod
