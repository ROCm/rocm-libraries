# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""VALU complex-fp16 MAC for interleaved real/imag halfwords."""

from rocisa.code import Module
from rocisa.container import VOP3PModifiers, vgpr
from rocisa.enum import DataTypeEnum
from rocisa.instruction import VFmaMixF32

from ..Common.DataType import DataType
from ..Component import MAC


class FMA_F16C_HPA(MAC):
    asmCaps = {"v_fma_mix_f32": True}
    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.ComplexHalf),
                              "MacDataTypeB": DataType(DataTypeEnum.ComplexHalf),
                              "HighPrecisionAccumulate": True}}

    def __call__(self, writer, tPA, tPB, m, innerUnroll):
        kernel = writer.states.kernel
        module = Module("FMA_F16C_HPA")
        module.addComment(self.commentHeader())

        ccA = kernel["ProblemType"]["ComplexConjugateA"]
        ccB = kernel["ProblemType"]["ComplexConjugateB"]
        tt0 = kernel["ThreadTile0"]

        for b in range(kernel["ThreadTile1"]):
            for a in range(tt0):
                for iui in range(innerUnroll):
                    # A and B each hold one [real, imag] complex element per VGPR.
                    aPacked = vgpr("ValuA_X%d_I%d+%d" % (m, iui, a))
                    bPacked = vgpr("ValuB_X%d_I%d+%d" % (m, iui, b))
                    cReal = vgpr("ValuC+%d" % ((a + b * tt0) * 2))
                    cImag = vgpr("ValuC+%d" % ((a + b * tt0) * 2 + 1))

                    def fma(dst, aHalf, bHalf, negateA=False):
                        module.add(VFmaMixF32(
                            dst=dst,
                            src0=aPacked.getMinus() if negateA else aPacked,
                            src1=bPacked,
                            src2=dst,
                            vop3=VOP3PModifiers(op_sel=[aHalf, bHalf, 0],
                                                op_sel_hi=[1, 1, 0])))

                    fma(cReal, 0, 0)                 # Cr += Ar * Br
                    fma(cReal, 1, 1, ccA == ccB)    # Cr -= Ai * Bi unless one input is conjugated
                    fma(cImag, 0, 1, ccB)           # Ci += Ar * Bi
                    fma(cImag, 1, 0, ccA)           # Ci += Ai * Br

        return module
