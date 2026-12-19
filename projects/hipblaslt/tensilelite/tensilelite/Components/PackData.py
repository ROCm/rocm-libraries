################################################################################
#
# Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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

from rocisa import rocIsa
from rocisa.code import Module
from rocisa.container import vgpr, sgpr,SDWAModifiers, VOP3PModifiers
from rocisa.enum import DataTypeEnum, SelectBit, UnusedBit, SaturateCastType, HighBitSel
from rocisa.instruction import VAdd3U32, VCvtF32toF16, VLShiftRightB32, \
                            VCmpUF32, VCndMaskB32, VCvtPkF32toFP8, VCvtPkF32toBF8, \
                            VCmpClassF32, VOrB32, VPackF16toB32, \
                            VAndOrB32, VBfeU32, VPermB32, VLShiftLeftB16, SNop, VMed3F32, \
                            VCvtPkF32toBF16, VCvtPkF32toF16, VAndB32, \
                            VMovB32, VLShiftLeftB32, VCvtScalePk8F32toFP8, VCvtScalePk8F32toBF8, \
                            VCvtSRF32toFP8, VCvtScaleSRPkF32toFP8, VPrngB32, MacroInstruction, \
                            VMaximumMinimumF32, VFmaPKF32
from rocisa.functions import VSaturateCastInt
from rocisa.macro import PseudoRandomGeneratorModule

from ..Common.DataType import DataType
from ..Component import PackData
from rocisa.instruction import ECvtF32toF16, t16

def formatting(idx, inputPrefix, prefixOffset):
    if inputPrefix:
        return (inputPrefix + "%u"%(idx-prefixOffset))
    else:
        return idx

class PackData_F16(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.Half)}}
    def __call__(self, gwvw, destIdx, elementSumIdx, tmpVgpr=None, inputPrefix="", prefixOffset=0):
        module = Module("PackData F16")
        ti = rocIsa.getInstance()
        if gwvw == 1:
            formatVgpr = formatting(elementSumIdx, inputPrefix, prefixOffset)
            # sel=LOW writes vD.l (required on true16, SDWA WORD_0 on legacy).
            module.add(ECvtF32toF16(dst=vgpr(destIdx), src=vgpr(formatVgpr), sel=HighBitSel.LOW, comment="convert C to fp16"))
            return module

        assert (gwvw % 2 == 0)
        for vi in range(0, gwvw):
            sumIdxV = elementSumIdx + vi
            formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)
            formatVgpr_1 = formatting(sumIdxV - 1, inputPrefix, prefixOffset)
            if tmpVgpr:
                tmpDst   = tmpVgpr + vi
                tmpDst_1 = tmpVgpr + vi - 1
            else:
                tmpDst   = formatVgpr
                tmpDst_1 = formatting(sumIdxV-1, inputPrefix, prefixOffset)

            if ti.getAsmCaps()["HasPkF16CVT"]:
                # VCvtPkF32toF16: convert and pack a pair of elements by one instruction
                if vi%2 == 1:
                    d = destIdx + vi//2
                    module.add(VCvtPkF32toF16(dst=vgpr(d), src0=vgpr(formatVgpr_1), src1=vgpr(formatVgpr), comment="convert C to fp16 and pack with neighbor"))
            else:
                # sel=LOW writes vD.l (VPackF16toB32 below reads the low 16 bits).
                module.add(ECvtF32toF16(dst=vgpr(tmpDst), src=vgpr(formatVgpr), sel=HighBitSel.LOW, comment="convert C to fp16"))
                if vi%2 == 1:
                    d = destIdx + vi//2
                    module.add(VPackF16toB32(dst=vgpr(d), src0=vgpr(tmpDst_1), src1=vgpr(tmpDst), \
                            comment="Pack with neighbor"))
        return module

class PackData_F16C(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.ComplexFloat),
                              "DestDataType": DataType(DataTypeEnum.ComplexHalf)}}

    def __call__(self, gwvw, destIdx, elementSumIdx, inputPrefix="", prefixOffset=0):
        module = Module("PackData F16C")
        for vi in range(gwvw):
            # The indices here are logical complex values. Each source uses
            # two physical f32 VGPRs; each packed output uses one dword.
            srcReal = formatting(2 * (elementSumIdx + vi), inputPrefix, prefixOffset)
            srcImag = formatting(2 * (elementSumIdx + vi) + 1, inputPrefix, prefixOffset)
            module.add(VCvtPkF32toF16(dst=vgpr(2 * destIdx + vi),
                                      src0=vgpr(srcReal), src1=vgpr(srcImag),
                                      comment="pack complex fp16 real low, imag high"))
        return module


class PackData_BF16C(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.ComplexFloat),
                              "DestDataType": DataType(DataTypeEnum.ComplexBFloat16)}}

    def __call__(self, gwvw, destIdx, elementSumIdx, inputPrefix="", prefixOffset=0):
        module = Module("PackData BF16C")
        for vi in range(gwvw):
            srcReal = formatting(2 * (elementSumIdx + vi), inputPrefix, prefixOffset)
            srcImag = formatting(2 * (elementSumIdx + vi) + 1, inputPrefix, prefixOffset)
            module.add(VCvtPkF32toBF16(dst=vgpr(2 * destIdx + vi),
                                       src0=vgpr(srcReal), src1=vgpr(srcImag),
                                       comment="pack complex bf16 real low, imag high"))
        return module


class PackData_BF16(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.BFloat16)}}

    # Elements (registers) the interleaved conversion handles at once: one temporary each.
    INTERLEAVE_WIDTH = 4
    # v_perm_b32 selector: the high halves of its two sources, hi16(src0):hi16(src1).
    PACK_HIGH_HALVES = "0x07060302"

    @staticmethod
    def interleaveOn(kernel, archCaps, asmCaps):
        """Whether a kernel may convert its bf16 elements interleaved. The registers it takes
        (INTERLEAVE_WIDTH - 1 more temporaries and a second lane mask) are borrowed by the store
        while it emits a conversion, where the pools have them free. Only RDNA (gfx10, gfx11,
        gfx120x: the targets with vgpr banks and no f32 -> bf16 conversion instruction), which
        round with vector ALU instructions; not the subtile or the compact loop store, which
        convert on their own paths."""
        problemType = kernel["ProblemType"]
        return bool(archCaps["VgprBank"]
                    and not asmCaps["HasBF16CVT"]
                    and problemType["DestDataType"].isBFloat16() and problemType["HighPrecisionAccumulate"]
                    and not kernel.get("UseSubtileImpl") and not kernel["CompactLoopStore"])

    @staticmethod
    def canInterleave(bf16CVTVgprStruct):
        """True when the target converts f32 -> bf16 with vector ALU instructions and the store has
        a temporary per element and a second lane mask (vgprBf16TempExtra / sgprBf16Mask2)."""
        return (getattr(bf16CVTVgprStruct, "vgprBf16TempExtra", -1) >= 0
                and getattr(bf16CVTVgprStruct, "sgprBf16Mask2", -1) >= 0
                and not rocIsa.getInstance().getAsmCaps()["HasBF16CVT"])

    def interleaved(self, gwvw, destIdxs, elementSumIdxs, bf16CVTVgprStruct, tmpS01, laneSGPRC, inputPrefix="", prefixOffset=0,
                    permPack=False, keepHigh=False):
        """Converts the elements of one or more stores of gwvw elements each (at most
        INTERLEAVE_WIDTH elements in all) operation by operation instead of element by element.
        The stores keep their own destination: destIdxs[i] for the elements at elementSumIdxs[i].
        permPack and keepHigh: see __call__."""
        assert len(destIdxs) == len(elementSumIdxs) and gwvw * len(destIdxs) <= self.INTERLEAVE_WIDTH
        assert gwvw == 1 or gwvw % 2 == 0
        assert not keepHigh or (gwvw == 1 and list(destIdxs) == list(elementSumIdxs))
        module = Module("PackData BF16 interleaved")
        temps = [bf16CVTVgprStruct.vgprBf16Temp] + [bf16CVTVgprStruct.vgprBf16TempExtra + i for i in range(self.INTERLEAVE_WIDTH - 1)]
        masks = [tmpS01, bf16CVTVgprStruct.sgprBf16Mask2]
        src   = [formatting(e + vi, inputPrefix, prefixOffset) for e in elementSumIdxs for vi in range(gwvw)]
        n     = len(src)
        for i in range(n):
            module.add(VBfeU32(dst=vgpr(temps[i]), src0=vgpr(src[i]), src1=16, src2=1, comment="Non-Nan case: store lsb of bf16" ))
        for i in range(n):
            module.add(VAdd3U32(dst=vgpr(temps[i]), src0=vgpr(src[i]), src1=vgpr(temps[i]), src2=vgpr(bf16CVTVgprStruct.vgprBf16Inc), comment="Non-Nan case: add lsb and the increment for rounding" ))
        for i0 in range(0, n, 2):
            pair = range(i0, min(i0 + 2, n))
            for i in pair:
                module.add(VCmpUF32(dst=sgpr(masks[i - i0],laneSGPRC), src0=vgpr(src[i]), src1=vgpr(src[i]), comment="check Nan"))
            for i in pair:
                module.add(VCndMaskB32(dst=vgpr(src[i]), src0=vgpr(temps[i]), src1=vgpr(bf16CVTVgprStruct.vgprFp32Nan), src2=sgpr(masks[i - i0],laneSGPRC)))
        if gwvw == 1:
            if not keepHigh:
                for i in range(n):
                    module.add(VLShiftRightB32(dst=vgpr(destIdxs[i]), shiftHex=16, src=vgpr(src[i]), comment="convert C to bf16"))
            return module
        if permPack:
            for i in range(0, n, 2):
                module.add(VPermB32(dst=vgpr(destIdxs[i // gwvw] + (i % gwvw) // 2), src0=vgpr(src[i + 1]), src1=vgpr(src[i]), src2=self.PACK_HIGH_HALVES, comment="pack the bf16 of two elements to a dword"))
            return module
        for i in range(0, n, 2):
            module.add(VLShiftRightB32(dst=vgpr(src[i]), shiftHex=16, src=vgpr(src[i]), comment="convert C to bf16"))
        for i in range(0, n, 2):
            module.add(VAndOrB32(dst=vgpr(destIdxs[i // gwvw] + (i % gwvw) // 2), src0=vgpr(src[i + 1]), src1=vgpr(bf16CVTVgprStruct.vgprBf16Mask), src2=vgpr(src[i]), comment="pack two bf16 to dword"))
        return module

    def __call__(self, gwvw, destIdx, elementSumIdx, bf16CVTVgprStruct, tmpS01, laneSGPRC, tmpVgpr=None, inputPrefix="", prefixOffset=0,
                 permPack=False, keepHigh=False):
        """Converts the gwvw f32 elements at elementSumIdx to bf16 at destIdx, two to a register.

        Two options for targets that round with vector ALU instructions (the rounded value is the
        high half of a register) and have the instructions they need (RDNA):
        permPack: two elements are packed with one v_perm_b32 that takes their high halves,
          instead of a shift and a masked or.
        keepHigh: a single element stays where it was rounded, in the high half of its register
          (destIdx == elementSumIdx), for a store of that half; no shift."""
        ti = rocIsa.getInstance()
        assert not keepHigh or (gwvw == 1 and destIdx == elementSumIdx and not ti.getAsmCaps()["HasBF16CVT"])

        module = Module("PackData BF16")
        # Without a conversion instruction every element is a chain of four dependent vector ALU
        # instructions.  Given a temporary per element and a second lane mask (RDNA), the chains of the
        # elements of one store are emitted interleaved, so no instruction waits for the one before
        # it.  Same instructions on the same values as the sequential path below.
        # A store of more elements than there are temporaries is converted INTERLEAVE_WIDTH elements at a time.
        if gwvw > 1 and gwvw % 2 == 0 and tmpVgpr is None and self.canInterleave(bf16CVTVgprStruct):
            for first in range(0, gwvw, self.INTERLEAVE_WIDTH):
                module.add(self.interleaved(min(self.INTERLEAVE_WIDTH, gwvw - first), [destIdx + first // 2], [elementSumIdx + first],
                                            bf16CVTVgprStruct, tmpS01, laneSGPRC, inputPrefix=inputPrefix, prefixOffset=prefixOffset,
                                            permPack=permPack))
            return module
        if gwvw == 1:
            vgprBf16Temp = bf16CVTVgprStruct.vgprBf16Temp
            vgprBf16Inc = bf16CVTVgprStruct.vgprBf16Inc
            vgprFp32Nan = bf16CVTVgprStruct.vgprFp32Nan
            vgprBf16Mask = bf16CVTVgprStruct.vgprBf16Mask

            formatVgpr = formatting(elementSumIdx, inputPrefix, prefixOffset)
            if ti.getAsmCaps()["HasBF16CVT"]:
                module.add(VCvtPkF32toBF16(dst=vgpr(destIdx), src0=vgpr(formatVgpr), src1=vgpr(formatVgpr), \
                                               comment="convert C to bf16 in gwvw==1"))
            else:
                module.add(VCmpUF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(formatVgpr), comment="check Nan"))
                module.add(VBfeU32(dst=vgpr(vgprBf16Temp), src0=vgpr(formatVgpr), src1=16, src2=1, comment="Non-Nan case: store lsb of bf16" ))
                module.add(VAdd3U32(dst=vgpr(vgprBf16Temp), src0=vgpr(formatVgpr), src1=vgpr(vgprBf16Temp), src2=vgpr(vgprBf16Inc), comment="Non-Nan case: add lsb and the increment for rounding" ))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprBf16Temp), src1=vgpr(vgprFp32Nan), src2=sgpr(tmpS01,laneSGPRC)))
                if not keepHigh:
                    module.add(VLShiftRightB32(dst=vgpr(destIdx), shiftHex=16, src=vgpr(formatVgpr), comment="convert C to bf16"))
            return module

        assert (gwvw % 2 == 0)
        for vi in range(0, gwvw):
            sumIdxV = elementSumIdx + vi
            formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)
            if tmpVgpr:
                tmpDst   = tmpVgpr + vi
                tmpDst_1 = tmpVgpr + vi - 1
            else:
                tmpDst   = formatVgpr
                tmpDst_1 = formatting(sumIdxV-1, inputPrefix, prefixOffset)

            if ti.getAsmCaps()["HasBF16CVT"]:
                # Read the inputs directly: tmpVgpr is only scratch for the non-CVT path below.
                if vi%2 == 1:
                    d = destIdx + vi//2
                    formatVgpr_1 = formatting(sumIdxV - 1, inputPrefix, prefixOffset)
                    module.add(VCvtPkF32toBF16(dst=vgpr(d), src0=vgpr(formatVgpr_1), src1=vgpr(formatVgpr), \
                                comment="convert C to bf16 and Pack with neighbor"))
            else:
                vgprBf16Temp = bf16CVTVgprStruct.vgprBf16Temp
                vgprBf16Inc = bf16CVTVgprStruct.vgprBf16Inc
                vgprFp32Nan = bf16CVTVgprStruct.vgprFp32Nan
                vgprBf16Mask = bf16CVTVgprStruct.vgprBf16Mask

                module.add(VCmpUF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(formatVgpr), comment="check Nan"))
                module.add(VBfeU32(dst=vgpr(vgprBf16Temp), src0=vgpr(formatVgpr), src1=16, src2=1, comment="Non-Nan case: store lsb of bf16" ))
                module.add(VAdd3U32(dst=vgpr(vgprBf16Temp), src0=vgpr(formatVgpr), src1=vgpr(vgprBf16Temp), src2=vgpr(vgprBf16Inc), comment="Non-Nan case: add lsb and the increment for rounding" ))
                module.add(VCndMaskB32(dst=vgpr(tmpDst), src0=vgpr(vgprBf16Temp), src1=vgpr(vgprFp32Nan), src2=sgpr(tmpS01,laneSGPRC)))
                if permPack:
                    if vi%2 == 1:
                        module.add(VPermB32(dst=vgpr(destIdx + vi//2), src0=vgpr(tmpDst), src1=vgpr(tmpDst_1), src2=self.PACK_HIGH_HALVES, comment="pack the bf16 of two elements to a dword"))
                elif vi%2 == 0:
                    module.add(VLShiftRightB32(dst=vgpr(tmpDst), shiftHex=16, src=vgpr(tmpDst), comment="convert C to bf16"))
                elif vi%2 == 1:
                    d = destIdx + vi//2
                    module.add(VAndOrB32(dst=vgpr(d), src0=vgpr(tmpDst), src1=vgpr(vgprBf16Mask), src2=vgpr(tmpDst_1), comment="pack two bf16 to dword"))

        return module

class PackData_FLOAT8(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.Float8), "StochasticRounding": False}}
    def __call__(self, gwvw, destIdx, elementSumIdx, fp8CVTVgprStruct, tmpS01, laneSGPRC, inputPrefix="", prefixOffset=0):
        vgprFp8NanInf = fp8CVTVgprStruct.vgprFp8NanInf
        vgprFp8Temp   = fp8CVTVgprStruct.vgprFp8Temp
        vgprFp8Min    = fp8CVTVgprStruct.vgprFp8Min
        vgprFp8Max    = fp8CVTVgprStruct.vgprFp8Max

        module = Module("PackData float8")

        # Use v_cvt_scalef32_pk8_fp8_f32 when gwvw is a multiple of 8 and hardware supports it
        if gwvw % 8 == 0:
            ti = rocIsa.getInstance()
            if ti.getAsmCaps().get("HasCvtScalePk8Fp8F32", False):
                useMaxMin = ti.getAsmCaps().get("HasVMaximumMinimumF32", False)
                for groupIdx in range(gwvw // 8):
                    srcVgpr = formatting(elementSumIdx + groupIdx * 8, inputPrefix, prefixOffset)
                    # v_cvt_scalef32_pk8 does not support HW saturation; clamp first.
                    if useMaxMin:
                        # Equivalent to the cmp_class/med3/cndmask sequence below: x*0+x maps +/-inf to
                        # NaN and leaves finite values unchanged; the NaN-propagating clamp then keeps
                        # NaN and saturates finite values to [Min, Max]. Only the NaN sign for +inf differs.
                        for pi in range(4):
                            pv = formatting(elementSumIdx + groupIdx * 8 + pi * 2, inputPrefix, prefixOffset)
                            module.add(VFmaPKF32(dst=vgpr(pv, 2), src0=vgpr(pv, 2), src1=0, src2=vgpr(pv, 2),
                                                  comment="x*0+x: +/-inf -> NaN, finite unchanged"))
                        for vi in range(8):
                            fv = formatting(elementSumIdx + groupIdx * 8 + vi, inputPrefix, prefixOffset)
                            module.add(VMaximumMinimumF32(dst=vgpr(fv), src0=vgpr(fv), src1=vgpr(vgprFp8Min), src2=vgpr(vgprFp8Max),
                                                          comment="clamp to [Min, Max], NaN propagates"))
                    else:
                        for vi in range(8):
                            fv = formatting(elementSumIdx + groupIdx * 8 + vi, inputPrefix, prefixOffset)
                            module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(fv), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                            module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(fv), src1=vgpr(vgprFp8Min), src2=vgpr(vgprFp8Max)))
                            module.add(VCndMaskB32(dst=vgpr(fv), src0=vgpr(vgprFp8Temp), src1=vgpr(fv), src2=sgpr(tmpS01,laneSGPRC)))
                    d = destIdx + groupIdx * 2
                    # Pass scale as float 1.0, not the 0x3f800000 int bits: a float literal is
                    # recognized as an inline constant, so size accounting does not count it as a
                    # separate 32-bit literal word (which mismatches the real ELF .text size).
                    module.add(VCvtScalePk8F32toFP8(dst=vgpr(d, 2), src=vgpr(srcVgpr, 8),
                                                    scale=1.0, comment="convert 8xF32 to 8xFP8"))
                return module

        pos = 0
        for vi in range(0, gwvw):
            sumIdxV = elementSumIdx + vi
            formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)
            d = destIdx + vi//4
            if (vi + 1 >= gwvw) and (gwvw % 2 == 1):
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(formatVgpr), src1= vgpr(vgprFp8Min), src2=vgpr(vgprFp8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprFp8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCvtPkF32toFP8(dst=vgpr(d), src0=vgpr(formatVgpr), src1=vgpr(formatVgpr), vop3=VOP3PModifiers(op_sel=[0,0,0])))
            if vi%2 == 1:
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1= vgpr(vgprFp8Min),src2=vgpr(vgprFp8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src0=vgpr(vgprFp8Temp), src1=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(formatVgpr), src1= vgpr(vgprFp8Min), src2=vgpr(vgprFp8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprFp8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCvtPkF32toFP8(dst=vgpr(d), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(formatVgpr), vop3=VOP3PModifiers(op_sel=[0,0,pos])))
                pos = int(not pos)
        return module

class PackData_FLOAT8_fnuz(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.Float8_fnuz), "StochasticRounding": False}}
    def __call__(self, gwvw, destIdx, elementSumIdx, fp8CVTVgprStruct, tmpS01, laneSGPRC, inputPrefix="", prefixOffset=0):
        vgprFp8NanInf = fp8CVTVgprStruct.vgprFp8NanInf
        vgprFp8Temp   = fp8CVTVgprStruct.vgprFp8Temp
        vgprFp8Min    = fp8CVTVgprStruct.vgprFp8Min
        vgprFp8Max    = fp8CVTVgprStruct.vgprFp8Max

        module = Module("PackData float8_fnuz")
        pos = 0
        for vi in range(0, gwvw):
            sumIdxV = elementSumIdx + vi
            formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)
            d = destIdx + vi//4
            if (vi + 1 >= gwvw) and (gwvw % 2 == 1):
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(formatVgpr), src1= vgpr(vgprFp8Min), src2=vgpr(vgprFp8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprFp8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCvtPkF32toFP8(dst=vgpr(d), src0=vgpr(formatVgpr), src1=vgpr(formatVgpr), vop3=VOP3PModifiers(op_sel=[0,0,0])))
            if vi%2 == 1:
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1= vgpr(vgprFp8Min),src2=vgpr(vgprFp8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src0=vgpr(vgprFp8Temp), src1=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(formatVgpr), src1= vgpr(vgprFp8Min), src2=vgpr(vgprFp8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprFp8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCvtPkF32toFP8(dst=vgpr(d), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(formatVgpr), vop3=VOP3PModifiers(op_sel=[0,0,pos])))
                pos = int(not pos)
        return module

class PackData_BF8(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.BFloat8)}}
    def __call__(self, gwvw, destIdx, elementSumIdx, bf8CVTVgprStruct, tmpS01, laneSGPRC, inputPrefix="", prefixOffset=0):
        vgprBF8NanInf = bf8CVTVgprStruct.vgprBF8NanInf
        vgprBF8Temp   = bf8CVTVgprStruct.vgprBF8Temp
        vgprBF8Min    = bf8CVTVgprStruct.vgprBF8Min
        vgprBF8Max    = bf8CVTVgprStruct.vgprBF8Max

        module = Module("PackData bfloat8")

        # Use v_cvt_scalef32_pk8_bf8_f32 when gwvw is a multiple of 8 and hardware supports it
        if gwvw % 8 == 0:
            ti = rocIsa.getInstance()
            if ti.getAsmCaps().get("HasCvtScalePk8Bf8F32", False):
                for groupIdx in range(gwvw // 8):
                    srcVgpr = formatting(elementSumIdx + groupIdx * 8, inputPrefix, prefixOffset)
                    # v_cvt_scalef32_pk8 does not support HW saturation; clamp first.
                    for vi in range(8):
                        fv = formatting(elementSumIdx + groupIdx * 8 + vi, inputPrefix, prefixOffset)
                        module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(fv), src1=vgpr(vgprBF8NanInf), comment="Nan and +/- inf"))
                        module.add(VMed3F32(dst=vgpr(vgprBF8Temp), src0=vgpr(fv), src1=vgpr(vgprBF8Min), src2=vgpr(vgprBF8Max)))
                        module.add(VCndMaskB32(dst=vgpr(fv), src0=vgpr(vgprBF8Temp), src1=vgpr(fv), src2=sgpr(tmpS01,laneSGPRC)))
                    d = destIdx + groupIdx * 2
                    # Pass scale as float 1.0, not the 0x3f800000 int bits: a float literal is
                    # recognized as an inline constant, so size accounting does not count it as a
                    # separate 32-bit literal word (which mismatches the real ELF .text size).
                    module.add(VCvtScalePk8F32toBF8(dst=vgpr(d, 2), src=vgpr(srcVgpr, 8),
                                                    scale=1.0, comment="convert 8xF32 to 8xBF8"))
                return module

        pos = 0
        for vi in range(0, gwvw):
            sumIdxV = elementSumIdx + vi
            formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)
            d = destIdx + vi//4
            if (vi + 1 >= gwvw) and (gwvw % 2 == 1):
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprBF8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprBF8Temp), src0=vgpr(formatVgpr), src1= vgpr(vgprBF8Min), src2=vgpr(vgprBF8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprBF8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCvtPkF32toBF8(dst=vgpr(d), src0=vgpr(formatVgpr), src1=vgpr(formatVgpr), vop3=VOP3PModifiers(op_sel=[0,0,0])))
            if vi%2 == 1:
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(vgprBF8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprBF8Temp), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1= vgpr(vgprBF8Min),src2=vgpr(vgprBF8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src0=vgpr(vgprBF8Temp), src1=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src2=sgpr(tmpS01,laneSGPRC)))

                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprBF8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprBF8Temp), src0=vgpr(formatVgpr), src1= vgpr(vgprBF8Min), src2=vgpr(vgprBF8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprBF8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCvtPkF32toBF8(dst=vgpr(d), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(formatVgpr), vop3=VOP3PModifiers(op_sel=[0,0,pos])))
                pos = int(not pos)
        return module

class PackData_BF8_fnuz(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.BFloat8_fnuz)}}
    def __call__(self, gwvw, destIdx, elementSumIdx, bf8CVTVgprStruct, tmpS01, laneSGPRC, inputPrefix="", prefixOffset=0):
        vgprBF8NanInf = bf8CVTVgprStruct.vgprBF8NanInf
        vgprBF8Temp   = bf8CVTVgprStruct.vgprBF8Temp
        vgprBF8Min    = bf8CVTVgprStruct.vgprBF8Min
        vgprBF8Max    = bf8CVTVgprStruct.vgprBF8Max

        module = Module("PackData bfloat8")
        pos = 0
        for vi in range(0, gwvw):
            sumIdxV = elementSumIdx + vi
            formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)
            d = destIdx + vi//4
            if (vi + 1 >= gwvw) and (gwvw % 2 == 1):
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprBF8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprBF8Temp), src0=vgpr(formatVgpr), src1= vgpr(vgprBF8Min), src2=vgpr(vgprBF8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprBF8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCvtPkF32toBF8(dst=vgpr(d), src0=vgpr(formatVgpr), src1=vgpr(formatVgpr), vop3=VOP3PModifiers(op_sel=[0,0,0])))
            if vi%2 == 1:
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(vgprBF8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprBF8Temp), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1= vgpr(vgprBF8Min),src2=vgpr(vgprBF8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src0=vgpr(vgprBF8Temp), src1=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src2=sgpr(tmpS01,laneSGPRC)))

                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprBF8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprBF8Temp), src0=vgpr(formatVgpr), src1= vgpr(vgprBF8Min), src2=vgpr(vgprBF8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprBF8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
                module.add(VCvtPkF32toBF8(dst=vgpr(d), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(formatVgpr), vop3=VOP3PModifiers(op_sel=[0,0,pos])))
                pos = int(not pos)
        return module

class PackData_INT8(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Int32), "DestDataType": DataType(DataTypeEnum.Int8)}}
    def __call__(self, gwvw, destIdx, elementSumIdx, i8CVTVgprStruct, tmpS01, SaturateTypeInt8 = SaturateCastType.NORMAL, inputPrefix="", prefixOffset=0):
        vgprI8Mask0 = i8CVTVgprStruct.vgprI8Mask0
        vgprI8Mask1 = i8CVTVgprStruct.vgprI8Mask1
        vgprI8Temp0 = i8CVTVgprStruct.vgprI8Temp0
        vgprI8Temp1 = i8CVTVgprStruct.vgprI8Temp1

        ti = rocIsa.getInstance()
        module = Module("PackData int8")
        gwvw4 = (gwvw // 4) * 4
        for vi in range(0, gwvw4):
            sumIdxV = elementSumIdx + vi
            formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)

            if vi%4 == 3:
                d = destIdx + vi//4
                for i in reversed(range(0, 4)):
                    module.add(VSaturateCastInt(vgpr(formatting(sumIdxV-i, inputPrefix, prefixOffset)), vgprI8Temp0, tmpS01, -128, 127, type=SaturateTypeInt8, initGpr=(i%4 == 3)))
                module.add(VLShiftLeftB16(dst=t16(vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), HighBitSel.LOW), shiftHex=8, src=t16(vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), HighBitSel.LOW)))
                module.add(VLShiftLeftB16(dst=t16(vgpr(formatting(sumIdxV-0, inputPrefix, prefixOffset)), HighBitSel.LOW), shiftHex=8, src=t16(vgpr(formatting(sumIdxV-0, inputPrefix, prefixOffset)), HighBitSel.LOW)))
                if ti.getArchCaps()["NoSDWA"]:
                    module.add(VMovB32(vgpr(vgprI8Mask0), "0xFF", comment="bits 7:0")) # src0_sel=SelectBit.BYTE_0
                    module.add(VAndB32(dst=vgpr(vgprI8Temp0), src0=vgpr(formatting(sumIdxV-3, inputPrefix, prefixOffset)), \
                                       src1=vgpr(vgprI8Mask0)))
                    module.add(VOrB32(dst=vgpr(formatting(sumIdxV-3, inputPrefix, prefixOffset)), src0=vgpr(vgprI8Temp0), \
                                      src1=vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), sdwa=None))
                else:
                    module.add(VOrB32(dst=vgpr(formatting(sumIdxV-3, inputPrefix, prefixOffset)), \
                                      src0=vgpr(formatting(sumIdxV-3, inputPrefix, prefixOffset)), \
                                      src1=vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), \
                                      sdwa=SDWAModifiers(dst_sel=SelectBit.DWORD, dst_unused=UnusedBit.UNUSED_PAD, \
                                                         src0_sel=SelectBit.BYTE_0, src1_sel=SelectBit.DWORD)))
                if ti.getArchCaps()["SDWAWait"]:
                    module.add(SNop(waitState=0, comment="1 wait states"))
                if ti.getArchCaps()["NoSDWA"]:
                    module.add(VMovB32(vgpr(vgprI8Mask0), "0xFF", comment="bits 7:0")) # src0_sel=SelectBit.BYTE_0
                    module.add(VAndB32(dst=vgpr(vgprI8Temp0), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), \
                                       src1=vgpr(vgprI8Mask0)))
                    module.add(VOrB32(dst=vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), src0=vgpr(vgprI8Temp0), src1=vgpr(formatVgpr), sdwa=None))
                    module.add(VLShiftLeftB32(dst=vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), src=vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), shiftHex=16, comment=""))
                else:
                    module.add(VOrB32(dst=vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), \
                                      src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), src1=vgpr(formatVgpr), \
                                      sdwa=SDWAModifiers(dst_sel=SelectBit.WORD_1, dst_unused=UnusedBit.UNUSED_PAD, \
                                                         src0_sel=SelectBit.BYTE_0, src1_sel=SelectBit.DWORD)))
                if ti.getArchCaps()["SDWAWait"]:
                    module.add(SNop(waitState=0, comment="1 wait states"))
                if ti.getArchCaps()["NoSDWA"]:
                    module.add(VMovB32(vgpr(vgprI8Mask0), "0xFFFF", comment="bits 15:0")) # src0_sel=SelectBit.WORD_0
                    module.add(VAndB32(dst=vgpr(vgprI8Temp0), src0=vgpr(formatting(sumIdxV-3, inputPrefix, prefixOffset)), \
                                       src1=vgpr(vgprI8Mask0)))
                    module.add(VOrB32(dst=vgpr(d), src0=vgpr(vgprI8Temp0), \
                                      src1=vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), sdwa=None))
                else:
                    module.add(VOrB32(dst=vgpr(d), src0=vgpr(formatting(sumIdxV-3, inputPrefix, prefixOffset)), \
                                      src1=vgpr(formatting(sumIdxV-2, inputPrefix, prefixOffset)), \
                                      sdwa=SDWAModifiers(dst_sel=SelectBit.DWORD, dst_unused=UnusedBit.UNUSED_PAD, \
                                                         src0_sel=SelectBit.WORD_0, src1_sel=SelectBit.DWORD)))
                if ti.getArchCaps()["SDWAWait"]:
                    module.add(SNop(waitState=0, comment="1 wait states"))
        # Left
        for vi in range(gwvw4, gwvw):
            sumIdxV = elementSumIdx + vi
            formatVgpr = formatting(sumIdxV, inputPrefix, prefixOffset)
            d = destIdx + vi//4

            if vi%2 == 1:
                for i in reversed(range(0, 2)):
                    module.add(VSaturateCastInt(vgpr(formatting(sumIdxV-i, inputPrefix, prefixOffset)), vgprI8Temp0, tmpS01, -128, 127, type=SaturateTypeInt8, initGpr=(i%2 == 1)))
                module.add(VLShiftLeftB16(dst=t16(vgpr(formatVgpr), HighBitSel.LOW), shiftHex=8, src=t16(vgpr(formatVgpr), HighBitSel.LOW)))
                if ti.getArchCaps()["NoSDWA"]:
                    module.add(VMovB32(vgpr(vgprI8Mask0), "0xFF", comment="bits 7:0")) # src0_sel=SelectBit.BYTE_0
                    module.add(VAndB32(dst=vgpr(vgprI8Temp0), src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), \
                                       src1=vgpr(vgprI8Mask0)))
                    module.add(VOrB32(dst=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), \
                                      src0=vgpr(vgprI8Temp0), src1=vgpr(formatVgpr), sdwa=None))
                else:
                    module.add(VOrB32(dst=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), \
                                      src0=vgpr(formatting(sumIdxV-1, inputPrefix, prefixOffset)), \
                                      src1=vgpr(formatVgpr), \
                                      sdwa=SDWAModifiers(dst_sel=SelectBit.DWORD, dst_unused=UnusedBit.UNUSED_PAD, \
                                                         src0_sel=SelectBit.BYTE_0, src1_sel=SelectBit.DWORD)))
                if ti.getArchCaps()["SDWAWait"]:
                    module.add(SNop(waitState=0, comment="1 wait states"))
            elif vi + 1 >= gwvw:
                module.add(VSaturateCastInt(vgpr(formatVgpr), vgprI8Temp0, tmpS01, -128, 127, type=SaturateTypeInt8, initGpr=True))
        return module

class PackData_FLOAT8_SR(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.Float8), "StochasticRounding": True}}
    def __call__(self, gwvw, destIdx, elementSumIdx, fp8CVTVgprStruct, tmpS01, laneSGPRC, vgprTmp, inputPrefix="", prefixOffset=0, alphaScale=1.0):
        """
        Pack F32 data to FP8 with stochastic rounding.
        """
        ti = rocIsa.getInstance()
        vgprFp8NanInf = fp8CVTVgprStruct.vgprFp8NanInf
        vgprFp8Temp   = fp8CVTVgprStruct.vgprFp8Temp
        vgprFp8Min    = fp8CVTVgprStruct.vgprFp8Min
        vgprFp8Max    = fp8CVTVgprStruct.vgprFp8Max
        vRand = vgprTmp #seed
        if not ti.getAsmCaps()["v_prng_b32"]:
            vTemp0 = vgprTmp+1
            vTemp1 = vgprTmp+2

        module = Module("PackData float8 with stochastic rounding")

        def addTruncateAndPRNG(formatVgpr, skipTruncate=False):
            if not skipTruncate:
                module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(formatVgpr), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(formatVgpr), src1=vgpr(vgprFp8Min), src2=vgpr(vgprFp8Max)))
                module.add(VCndMaskB32(dst=vgpr(formatVgpr), src0=vgpr(vgprFp8Temp), src1=vgpr(formatVgpr), src2=sgpr(tmpS01,laneSGPRC)))
            if ti.getAsmCaps()["v_prng_b32"]:
                # NOTE: Current PRNG seed implementation simply uses the value to be converted directly as seed.
                # For thread ID-based seed design, see the legacy PRND_GENERATOR approach in tensilelite/rocisa/rocisa/include/macro.hpp
                module.add(VPrngB32(dst=vgpr(vRand), src=vgpr(formatVgpr), comment="Pseudo Random Number Generator"))
            else:
                if ti.getAsmCaps()["HasVgprMSB"]:
                    module.add(PseudoRandomGeneratorModule(vRand, vgprFp8Temp, vTemp0, vTemp1))
                else:
                    module.add(MacroInstruction(name="PRND_GENERATOR", args=[vRand, vgprFp8Temp, vTemp0, vTemp1]))

        if gwvw % 8 == 0 and ti.getAsmCaps()["HasScaleSRPk8Cvt"]:
            # Packed path: convert 8 F32 elements to FP8 at once
            for groupIdx in range(gwvw // 8):
                srcStartVgpr = formatting(elementSumIdx + groupIdx * 8, inputPrefix, prefixOffset)
                # v_cvt_scalef32_sr_pk8 does not support HW saturation; clamp first.
                for vi in range(8):
                    fv = formatting(elementSumIdx + groupIdx * 8 + vi, inputPrefix, prefixOffset)
                    module.add(VCmpClassF32(dst=sgpr(tmpS01,laneSGPRC), src0=vgpr(fv), src1=vgpr(vgprFp8NanInf), comment="Nan and +/- inf"))
                    module.add(VMed3F32(dst=vgpr(vgprFp8Temp), src0=vgpr(fv), src1=vgpr(vgprFp8Min), src2=vgpr(vgprFp8Max)))
                    module.add(VCndMaskB32(dst=vgpr(fv), src0=vgpr(vgprFp8Temp), src1=vgpr(fv), src2=sgpr(tmpS01,laneSGPRC)))
                addTruncateAndPRNG(srcStartVgpr, skipTruncate=True)
                d = destIdx + groupIdx * 2  # Each group outputs 2 VGPRs (64-bit aligned)
                module.add(VCvtScaleSRPkF32toFP8(dst=vgpr(d, 2), src0=vgpr(srcStartVgpr, 8), src1=vgpr(vRand), scale=alphaScale))
        else:
            # Scalar path: convert one element at a time
            for vi in range(gwvw):
                formatVgpr = formatting(elementSumIdx + vi, inputPrefix, prefixOffset)
                addTruncateAndPRNG(formatVgpr)
                d = destIdx + vi // 4
                module.add(VCvtSRF32toFP8(dst=vgpr(d), src0=vgpr(formatVgpr), src1=vgpr(vRand), sels=[vi % 4]))

        return module

class PackData_FLOAT8_fnuz_SR(PackData_FLOAT8_SR):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.Float8_fnuz), "StochasticRounding": True}}

# Cvt is outside of this component, this is just a wrapper for ComputeDataType == float
class PackData_INT8_F32(PackData):
    kernel = {"ProblemType": {"ComputeDataType": DataType(DataTypeEnum.Float), "DestDataType": DataType(DataTypeEnum.Int8)}}
    packdata = PackData_INT8()
    def __call__(self, gwvw, destIdx, elementSumIdx, i8CVTVgprStruct, tmpS01, SaturateTypeInt8 = SaturateCastType.NORMAL, inputPrefix="", prefixOffset=0):
        return self.packdata(gwvw, destIdx, elementSumIdx, i8CVTVgprStruct, tmpS01, SaturateTypeInt8, inputPrefix, prefixOffset)
