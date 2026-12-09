# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Assembly writer for the MultipleBuffer PostGSU (output conversion) kernels.

The kernels are drop-in replacements for the HIP ones KernelWriterConversion
emits: same name, same kernel arguments (the packed argument struct followed by
batch_mode, additionalPaddingPerBatch, batchOffsetD and batchOffsetC; or for
grouped gemm wiTablePtr, deviceUserArgsPtr, argsPtr and gemm_count), and the
same launch the host computes in ContractionSolution::generateOutputConversionCall:
a 1D grid of 256-thread workgroups, each thread owning VW consecutive elements
along index 0. Each pointer-array batch and each grouped gemm takes whole
workgroups, so the batch or gemm is found once per workgroup in scalar code.

Each thread sums the GSU slices of the workspace W for its elements, applies
alpha and beta*C, converts to the destination type and stores D. A PostGSU<G>
kernel below GlobalSplitUPGR loads G slices and relies on the buffer range
check to read zero past the runtime gsu; the GlobalSplitUPGR kernel reloads G
slices at a time while at least G remain, then the remainder, like the HIP one.

Element indices are 32-bit, as the HIP kernels' buffer offsets are.
"""

from dataclasses import dataclass

from rocisa import rocIsa
from rocisa.code import Label, Module, SignatureBase, SrdUpperValue, ValueSet
from rocisa.container import VCC, GLOBALModifiers, HWRegContainer, MUBUFModifiers, sgpr, vgpr
from rocisa.enum import CacheScope, TemporalHint
from rocisa.enum import SignatureValueKind as SVK
from rocisa.instruction import (
    BufferLoadB128, BufferLoadB32, BufferLoadB64, BufferLoadU16,
    BufferStoreB16, BufferStoreB32, BufferStoreB64, GlobalPrefetchB8,
    SAddCU32, SAddU32, SAndB32, SAndSaveExecB32, SBranch, SCBranchExecZ, SCBranchSCC0,
    SCBranchSCC1, SCmpEQU32, SCmpGeU32, SCmpGtI32, SCmpLtI32, SCmpLtU32,
    SCSelectB32, SEndpgm, SLShiftLeftB32, SLShiftRightB32, SLoadB256, SLoadB32, SLoadB512,
    SLoadB64, SMovB32, SMovB64, SMulHIU32, SMulI32, SOrB32, SSetRegIMM32B32, SSubU32, SWaitCnt,
    VAddF32, VAddPKF32, VAddU32, VAndB32, VCmpGEU32, VCmpLtU32, VCndMaskB32, VCvtF32toU32,
    VCvtPkF32toBF16, VCvtU32toF32, VFmaF32, VLShiftLeftB32, VMovB32, VMulF32, VMulHIU32,
    VMulLOU32, VNop, VReadfirstlaneB32, VRcpIFlagF32, VSubU32,
)

from .Common import IsaVersion
from .Common.DataType import DataType

# Workgroup size fixed by the host (ContractionSolution::generateOutputConversionCall).
NUM_THREADS = 256
WAVEFRONT_SIZE = 32
_LOG2_NUM_THREADS = 8
# sizeof(argument_<name>) of the plain epilogue: D, W, C, alpha, beta, 6 strides,
# 3 sizes, gsu.
_ARG_STRUCT_BYTES = 72

# ISAs this writer emits for. Other ISAs keep the HIP kernels.
SUPPORTED_ISAS = frozenset({(12, 5, 0)})


def supportsProblemType(problemType) -> bool:
    """Whether the assembly writer covers a conversion kernel's problem type.

    Only the plain epilogue (alpha, beta*C) of a single-precision workspace with
    a bf16 destination is generated in assembly for now; every other variant
    keeps its HIP kernel.
    """
    pt = problemType
    if pt["UseE"] or pt["UseBias"] or pt["UseScaleAB"] or pt["UseScaleCD"] \
       or pt["UseScaleAlphaVec"] or pt["UseGateResidual"]:
        return False
    if pt["ActivationType"] != "none":
        return False
    if pt["DataType"].isInt8() or pt["DataType"].isInt32() or pt["DataType"].isDouble() \
       or pt["DataType"].isComplex():
        return False
    if not pt["ComputeDataType"].isSingle() or not pt["DestDataType"].isBFloat16():
        return False
    if not pt["StridedBatched"] or pt["NumIndicesC"] != 3 or pt["UseInitialStridesCD"]:
        return False
    if pt.get("StochasticRounding", False):
        return False
    return True


@dataclass(frozen=True)
class PostGSUAsmSpec:
    kernelName: str
    isa: IsaVersion
    vw: int            # elements per thread along index 0
    gsu: int           # slices per load batch, the <G> of PostGSU<G>
    unrollOnly: bool   # True: one batch of G slices; False: reload batches while G remain
    groupedGemm: bool
    destDataType: DataType


# SGPRs. The kernel arguments land in place with one s_load_b512 (bytes 0..63)
# and one s_load_b256 (bytes 64..95).
_SGPRS = (
    ("KernArgAddress", 0, 2),
    ("AddressD", 4, 2), ("AddressW", 6, 2), ("AddressC", 8, 2),
    ("Alpha", 10, 1), ("Beta", 11, 1),
    ("StrideD1J", 12, 1), ("StrideDK", 13, 1),
    ("StrideW1J", 14, 1), ("StrideWK", 15, 1),
    ("StrideC1J", 16, 1), ("StrideCK", 17, 1),
    ("Size0I", 18, 1), ("Size1J", 19, 1),
    ("SizeK", 20, 1), ("GSU", 21, 1),
    ("BatchMode", 22, 1), ("PaddingPerBatch", 23, 1),
    ("BatchOffsetD", 24, 2), ("BatchOffsetC", 26, 2),
    ("SrdW", 28, 4), ("SrdD", 32, 4), ("SrdC", 36, 4),
    ("WorkGroup0", 40, 1),
    ("SizeMN", 41, 1),
    ("NumVec0", 42, 1),       # Size0I / VW
    ("RcpNumVec0", 43, 1),    # reciprocal estimates for the per-thread divides
    ("RcpSize1J", 44, 1),
    ("Limit", 45, 1),         # threads (vector ids) below this own elements
    ("IdAdjust", 46, 1),      # padding vectors to drop from the id (batch_mode 1)
    ("StrideDKEff", 47, 1),   # StrideDK, or 0 when D is a pointer array
    ("StrideCKEff", 48, 1),
    ("SliceBytes", 49, 1),    # bytes between GSU slices of W
    ("BatchBytes", 50, 1),    # bytes of G slices
    ("GSURemain", 51, 1),
    ("SavedExec", 52, 1),
    ("Batch", 53, 1),
    ("Tmp", 54, 6),
    ("IdBase", 60, 1),        # vector id of the workgroup's first thread in its gemm
    ("RecordsW", 61, 1),      # bytes of W from SrdW's base to the end of the gsu slices
    # Grouped gemm: kernel arguments (s_load_b256, 4-aligned), then the gemm search.
    ("WiTablePtr", 64, 2), ("DeviceUserArgsPtr", 66, 2), ("ArgsPtr", 68, 2),
    ("GemmCount", 70, 1),
    ("GemmLeft", 71, 1), ("GemmRight", 72, 1), ("GemmMid", 73, 1),
    ("WiLeft", 74, 1), ("WiMid", 75, 1), ("WiTarget", 76, 1),
)
_NUM_SGPRS = 77

_V_SERIAL = 0
_V_ID = 1
_V_TMP = 2           # 2 temporaries
_V_IDX0, _V_IDX1, _V_IDX2 = 4, 5, 6
_V_FIRST_FREE = 7


def _s(name: str, n: int = 1):
    return sgpr(name, n)


class PostGSUAsmWriter:
    """Emits the assembly source of one PostGSU kernel."""

    def __init__(self, spec: PostGSUAsmSpec):
        assert spec.isa in SUPPORTED_ISAS, spec.isa
        assert spec.vw in (1, 2, 4), spec.vw
        assert spec.gsu >= 1, spec.gsu
        assert spec.destDataType.isBFloat16(), spec.destDataType
        self.spec = spec
        self.logVw = spec.vw.bit_length() - 1
        self.destBpe = int(spec.destDataType.numBytes())
        # Multi-dword VGPR operands must start on an even register.
        even = lambda v: v + (v & 1)
        self.vOffW = _V_FIRST_FREE                     # G offsets into W, one per slice
        self.vOffD = self.vOffW + spec.gsu
        self.vOffC = self.vOffD + 1
        self.vTemp = even(self.vOffC + 1)              # G x VW loaded workspace values
        self.vAcc = self.vTemp + spec.gsu * spec.vw    # VW sums
        self.vCD = even(self.vAcc + spec.vw)           # C on load, packed D on store: 2 VGPRs
        self.numVgprs = self.vCD + 2

    # ----------------------------------------------------------------- helpers
    def _temp(self, g: int, i: int = 0) -> int:
        return self.vTemp + g * self.spec.vw + i

    def _scalarReciprocal(self, module, sDst: str, sDiv: str, sTmp: str):
        """sDst: reciprocal of the uniform divisor scaled by 2^32, such that
        mul_hi(n, sDst) underestimates n / div by at most 2 for any 32-bit n (the
        float estimate refined by one Newton step, as the compiler's udiv does).
        Needs all lanes enabled for its VALU temporary."""
        v = vgpr(_V_TMP)
        module.add(VCvtU32toF32(v, _s(sDiv)))
        module.add(VRcpIFlagF32(v, v))
        module.add(VMulF32(v, "0x4f7ffffe", v, comment="scale by 2^32 - 512"))
        module.add(VCvtF32toU32(v, v))
        module.add(VReadfirstlaneB32(_s(sDst), v))
        module.add(SSubU32(_s(sTmp), 0, _s(sDiv)))
        module.add(SMulI32(_s(sTmp), _s(sTmp), _s(sDst)))
        module.add(SMulHIU32(_s(sTmp), _s(sDst), _s(sTmp)))
        module.add(SAddU32(_s(sDst), _s(sDst), _s(sTmp), comment="one Newton step"))

    def _scalarDivide(self, module, sQ: str, sN: str, sDiv: str, sRcp: str, sTmp: str):
        """sQ = sN / sDiv for uniform 32-bit values."""
        self._scalarReciprocal(module, sRcp, sDiv, sTmp)
        module.add(SMulHIU32(_s(sQ), _s(sN), _s(sRcp), comment="quotient estimate"))
        for _ in range(2):
            module.add(SMulI32(_s(sTmp), _s(sQ), _s(sDiv)))
            module.add(SSubU32(_s(sTmp), _s(sN), _s(sTmp)))
            module.add(SCmpGeU32(_s(sTmp), _s(sDiv), comment="remainder >= divisor ?"))
            module.add(SAddCU32(_s(sQ), _s(sQ), 0))

    def _vectorDivide(self, module, vQ: int, vR: int, vN: int, sDiv: str, sRcp: str):
        """vQ = vN / sDiv, vR = vN % sDiv, with sRcp from _scalarReciprocal.
        vN may alias vQ or vR."""
        t = vgpr(_V_TMP)
        q = vgpr(_V_TMP + 1)
        module.add(VMulHIU32(q, vgpr(vN), _s(sRcp), comment="quotient estimate"))
        module.add(VMulLOU32(t, q, _s(sDiv)))
        module.add(VSubU32(vgpr(vR), vgpr(vN), t))
        for _ in range(2):
            module.add(VCmpGEU32(VCC(), vgpr(vR), _s(sDiv), comment="remainder >= divisor ?"))
            module.add(VAddU32(t, 1, q))
            module.add(VCndMaskB32(q, q, t, VCC()))
            module.add(VSubU32(t, vgpr(vR), _s(sDiv)))
            module.add(VCndMaskB32(vgpr(vR), vgpr(vR), t, VCC()))
        module.add(VMovB32(vgpr(vQ), q))

    @staticmethod
    def _srdInit(module, srd: str, address: str, numRecords):
        """Buffer descriptor of address with numRecords bytes (an SGPR name or an int)."""
        module.add(SMovB32(_s(srd), _s(address)))
        module.add(SMovB32(_s(srd + "+1"), _s(address + "+1")))
        module.add(SMovB32(_s(srd + "+3"), "Srd127_96"))
        PostGSUAsmWriter._srdSetRecords(module, srd, numRecords)

    @staticmethod
    def _srdSetRecords(module, srd: str, numRecords):
        """num_records of a gfx125x descriptor: bits 101:57, so its low 7 bits go to
        Srd+1[31:25] and the next 32 to Srd+2 (KernelWriterAssembly._shiftSrdImpl)."""
        if isinstance(numRecords, int):
            module.add(SAndB32(_s(srd + "+1"), _s(srd + "+1"), "0x1ffffff"))
            module.add(SOrB32(_s(srd + "+1"), _s(srd + "+1"), hex((numRecords & 0x7F) << 25),
                              comment="num_records[6:0]"))
            module.add(SMovB32(_s(srd + "+2"), hex(numRecords >> 7), comment="num_records[38:7]"))
            return
        module.add(SAndB32(_s("Tmp+5"), _s(numRecords), "0x7f"))
        module.add(SLShiftLeftB32(_s("Tmp+5"), 25, _s("Tmp+5")))
        module.add(SAndB32(_s(srd + "+1"), _s(srd + "+1"), "0x1ffffff"))
        module.add(SOrB32(_s(srd + "+1"), _s(srd + "+1"), _s("Tmp+5"), comment="num_records[6:0]"))
        module.add(SLShiftRightB32(_s(srd + "+2"), 7, _s(numRecords), comment="num_records[38:7]"))

    @staticmethod
    def _loadBatchPointer(module, address: str, offset: str, bpe: int):
        """address = ((T**)address)[Batch] + offset / sizeof(T)."""
        module.add(SLShiftLeftB32(_s("Tmp"), 3, _s("Batch")))
        module.add(SAddU32(_s("Tmp"), _s(address), _s("Tmp")))
        module.add(SAddCU32(_s("Tmp+1"), _s(address + "+1"), 0))
        module.add(SLoadB64(_s(address, 2), _s("Tmp", 2), 0, comment="batch pointer"))
        module.add(SAndB32(_s("Tmp+2"), _s(offset), hex(0xFFFFFFFF & ~(bpe - 1)),
                           comment="whole elements of the batch offset"))
        module.add(SWaitCnt(kmcnt=0))
        module.add(SAddU32(_s(address), _s(address), _s("Tmp+2")))
        module.add(SAddCU32(_s(address + "+1"), _s(address + "+1"), _s(offset + "+1")))

    def _addSlice(self, module, g: int):
        vw = self.spec.vw
        if vw == 1:
            module.add(VAddF32(vgpr(self.vAcc), vgpr(self.vAcc), vgpr(self._temp(g))))
        else:
            for i in range(0, vw, 2):
                module.add(VAddPKF32(vgpr(self.vAcc + i, 2), vgpr(self.vAcc + i, 2),
                                     vgpr(self._temp(g, i), 2)))

    def _loadSlice(self, module, g: int):
        load = {1: BufferLoadB32, 2: BufferLoadB64, 4: BufferLoadB128}[self.spec.vw]
        module.add(load(dst=vgpr(self._temp(g), self.spec.vw), vaddr=vgpr(self.vOffW + g),
                        saddr=_s("SrdW", 4), soffset=0, mubuf=MUBUFModifiers(offen=True),
                        comment="W slice %u" % g))

    def _advanceSrdW(self, module):
        module.add(SAddU32(_s("SrdW"), _s("SrdW"), _s("BatchBytes"), comment="next G slices"))
        module.add(SAddCU32(_s("SrdW+1"), _s("SrdW+1"), 0))
        module.add(SSubU32(_s("RecordsW"), _s("RecordsW"), _s("BatchBytes")))
        self._srdSetRecords(module, "SrdW", "RecordsW")

    # ------------------------------------------------------------------ kernel
    def _signature(self) -> SignatureBase:
        sig = SignatureBase(kernelName=self.spec.kernelName,
                            kernArgsVersion=0,
                            codeObjectVersion="5",
                            groupSegmentSize=0,
                            sgprWorkGroup=(1, 0, 0),
                            vgprWorkItem=0,
                            flatWorkGroupSize=NUM_THREADS,
                            totalVgprs=self.numVgprs,
                            totalAgprs=0,
                            totalSgprs=_NUM_SGPRS)
        if self.spec.groupedGemm:
            # KernelWriterConversion.functionSignature, grouped gemm form.
            sig.addArg("wiTablePtr", SVK.SIG_GLOBALBUFFER, "u32", "generic")
            sig.addArg("deviceUserArgsPtr", SVK.SIG_GLOBALBUFFER, "struct", "generic")
            sig.addArg("argsPtr", SVK.SIG_GLOBALBUFFER, "struct", "generic")
            sig.addArg("gemm_count", SVK.SIG_VALUE, "u32")
            return sig
        # argument_<name>, the packed struct of KernelWriterConversion.functionArgument,
        # then the trailing arguments of its functionSignature.
        sig.addArg("D", SVK.SIG_GLOBALBUFFER, "struct", "generic")
        sig.addArg("W", SVK.SIG_GLOBALBUFFER, "f32", "generic")
        sig.addArg("C", SVK.SIG_GLOBALBUFFER, "struct", "generic")
        sig.addArg("alpha", SVK.SIG_VALUE, "f32")
        sig.addArg("beta", SVK.SIG_VALUE, "f32")
        for name in ("strideD1J", "strideDK", "strideW1J", "strideWK", "strideC1J", "strideCK",
                     "size0I", "size1J", "sizeK", "gsu", "batch_mode", "additionalPaddingPerBatch"):
            sig.addArg(name, SVK.SIG_VALUE, "u32")
        sig.addArg("batchOffsetD", SVK.SIG_VALUE, "i64")
        sig.addArg("batchOffsetC", SVK.SIG_VALUE, "i64")
        return sig

    def _prologue(self, module):
        if tuple(self.spec.isa[:2]) == (12, 5):
            # The gfx12.5 kernel entry the GEMM kernels get from stinkytofu's
            # InsertInitialUnclausedVmemPass: a defined SADDR, a first VALU, and a first
            # VMEM instruction outside a clause. SrdW is written only later.
            module.add(SMovB64(dst=_s("SrdW", 2), src=0, comment="entry prefetch base"))
            module.add(VNop(1))
            module.add(GlobalPrefetchB8(vgpr(0), _s("SrdW", 2),
                                        GLOBALModifiers(th=TemporalHint.TH_RT, scope=CacheScope.SCOPE_SE),
                                        comment="first VMEM instruction, outside a clause"))
        module.add(SSetRegIMM32B32(HWRegContainer(reg="HW_REG_WAVE_MODE", value=[25, 1]), 1,
                                   comment="REPLAY_MODE: multi VMEM group, as the HIP kernel"))
        module.add(SMovB32(_s("WorkGroup0"), "ttmp9", comment="workgroup id"))
        if self.spec.groupedGemm:
            module.add(SLoadB256(_s("WiTablePtr", 8), _s("KernArgAddress", 2), 0, comment="args 0..31"))
            module.add(SWaitCnt(kmcnt=0, comment="kernel args"))
            self._findGemm(module)
        else:
            module.add(SLoadB512(_s("AddressD", 16), _s("KernArgAddress", 2), 0, comment="args 0..63"))
            module.add(SLoadB256(_s("SizeK", 8), _s("KernArgAddress", 2), 64, comment="args 64..95"))
            module.add(SWaitCnt(kmcnt=0, comment="kernel args"))
            module.add(SLShiftLeftB32(_s("IdBase"), _LOG2_NUM_THREADS, _s("WorkGroup0")))

    def _findGemm(self, module):
        """Grouped gemm: the gemm of this workgroup and its argument struct.

        wiTable[i] is the first thread of gemm i. Every gemm takes whole workgroups,
        so the binary search of the HIP kernel (last gemm whose first thread is
        below id + 1) is done once per workgroup, on its first thread."""
        loop = Label("GemmSearch", "")
        loopEnd = Label("GemmSearchEnd", "")
        module.add(SMovB32(_s("GemmLeft"), 0))
        module.add(SMovB32(_s("GemmRight"), _s("GemmCount")))
        module.add(SMovB32(_s("WiLeft"), 0))
        module.add(SLShiftLeftB32(_s("WiTarget"), _LOG2_NUM_THREADS, _s("WorkGroup0")))
        module.add(SAddU32(_s("WiTarget"), _s("WiTarget"), 1, comment="first thread id + 1"))
        module.add(loop)
        module.add(SCmpGeU32(_s("GemmLeft"), _s("GemmRight")))
        module.add(SCBranchSCC1(loopEnd.getLabelName()))
        module.add(SAddU32(_s("GemmMid"), _s("GemmLeft"), _s("GemmRight")))
        module.add(SLShiftRightB32(_s("GemmMid"), 1, _s("GemmMid")))
        module.add(SLShiftLeftB32(_s("Tmp"), 2, _s("GemmMid")))
        module.add(SLoadB32(_s("WiMid"), _s("WiTablePtr", 2), _s("Tmp"), comment="wiTable[mid]"))
        module.add(SAddU32(_s("Tmp+1"), _s("GemmMid"), 1))
        module.add(SWaitCnt(kmcnt=0))
        module.add(SCmpLtU32(_s("WiMid"), _s("WiTarget")))
        module.add(SCSelectB32(_s("GemmLeft"), _s("Tmp+1"), _s("GemmLeft"), comment="left = mid + 1"))
        module.add(SCSelectB32(_s("WiLeft"), _s("WiMid"), _s("WiLeft")))
        module.add(SCSelectB32(_s("GemmRight"), _s("GemmRight"), _s("GemmMid"), comment="or right = mid"))
        module.add(SBranch(loop.getLabelName()))
        module.add(loopEnd)
        # argsPtr[left - 1]: the 72-byte argument struct, in the registers the
        # strided kernel loads its own arguments to.
        module.add(SSubU32(_s("Tmp"), _s("GemmLeft"), 1))
        module.add(SMulI32(_s("Tmp"), _s("Tmp"), _ARG_STRUCT_BYTES))
        module.add(SAddU32(_s("Tmp"), _s("ArgsPtr"), _s("Tmp")))
        module.add(SAddCU32(_s("Tmp+1"), _s("ArgsPtr+1"), 0))
        module.add(SLoadB512(_s("AddressD", 16), _s("Tmp", 2), 0, comment="argument struct 0..63"))
        module.add(SLoadB64(_s("SizeK", 2), _s("Tmp", 2), 64, comment="argument struct 64..71"))
        module.add(SLShiftLeftB32(_s("IdBase"), _LOG2_NUM_THREADS, _s("WorkGroup0")))
        module.add(SSubU32(_s("IdBase"), _s("IdBase"), _s("WiLeft"), comment="thread id within the gemm"))
        module.add(SWaitCnt(kmcnt=0, comment="argument struct"))

    def _setupBatch(self, module, endLabel: Label):
        """Thread bound, batch and stride selection for batch_mode 0 (strided) and
        1 (pointer array); grouped gemm has the strided form only. Mirrors
        KernelWriterConversion.kernelBody."""
        logVw = self.logVw
        module.add(SMulI32(_s("SizeMN"), _s("Size0I"), _s("Size1J")))
        module.add(SLShiftRightB32(_s("NumVec0"), logVw, _s("Size0I"), comment="Size0I / VW"))
        mode1 = Label("BatchMode1", "")
        modeEnd = Label("BatchModeEnd", "")
        if not self.spec.groupedGemm:
            module.add(SCmpEQU32(_s("BatchMode"), 0))
            module.add(SCBranchSCC0(mode1.getLabelName()))
        # Strided: threads below MN * SizeK / VW own elements.
        module.add(SMulI32(_s("Limit"), _s("SizeMN"), _s("SizeK")))
        module.add(SLShiftRightB32(_s("Limit"), logVw, _s("Limit")))
        module.add(SMovB32(_s("IdAdjust"), 0))
        module.add(SMovB32(_s("StrideDKEff"), _s("StrideDK")))
        module.add(SMovB32(_s("StrideCKEff"), _s("StrideCK")))
        if self.spec.groupedGemm:
            return
        module.add(SBranch(modeEnd.getLabelName()))
        # Pointer array: each batch spans MN + padding elements of the grid, a whole
        # number of workgroups, so the batch is uniform per workgroup.
        module.add(mode1)
        module.add(SAddU32(_s("Tmp+4"), _s("SizeMN"), _s("PaddingPerBatch"), comment="MN + padding"))
        module.add(SLShiftLeftB32(_s("Tmp+5"), _LOG2_NUM_THREADS + logVw, _s("WorkGroup0"),
                                  comment="first element of the workgroup"))
        self._scalarDivide(module, "Batch", "Tmp+5", "Tmp+4", "Tmp", "Tmp+1")
        module.add(SMulI32(_s("Limit"), _s("Batch"), _s("Tmp+4")))
        module.add(SAddU32(_s("Limit"), _s("Limit"), _s("SizeMN")))
        module.add(SLShiftRightB32(_s("Limit"), logVw, _s("Limit"), comment="end of the batch"))
        module.add(SMulI32(_s("IdAdjust"), _s("Batch"), _s("PaddingPerBatch")))
        module.add(SLShiftRightB32(_s("IdAdjust"), logVw, _s("IdAdjust"), comment="padding before the batch"))
        module.add(SMovB32(_s("StrideDKEff"), 0))
        module.add(SMovB32(_s("StrideCKEff"), 0))
        self._loadBatchPointer(module, "AddressD", "BatchOffsetD", self.destBpe)
        betaZero = Label("BatchPointerC_End", "")
        module.add(SAndB32(_s("Tmp+2"), _s("Beta"), "0x7fffffff"))
        module.add(SCmpEQU32(_s("Tmp+2"), 0, comment="C is not read when beta == 0"))
        module.add(SCBranchSCC1(betaZero.getLabelName()))
        self._loadBatchPointer(module, "AddressC", "BatchOffsetC", self.destBpe)
        module.add(betaZero)
        module.add(modeEnd)

    def _threadIndices(self, module, endLabel: Label):
        """IDX0/1/2: the indices of the thread's first element, with EXEC limited to
        the threads that own elements."""
        self._scalarReciprocal(module, "RcpNumVec0", "NumVec0", "Tmp")
        self._scalarReciprocal(module, "RcpSize1J", "Size1J", "Tmp")
        module.add(VAddU32(vgpr(_V_ID), _s("IdBase"), vgpr(_V_SERIAL), comment="vector id"))
        module.add(VCmpLtU32(VCC(), vgpr(_V_ID), _s("Limit")))
        module.add(SAndSaveExecB32(_s("SavedExec"), VCC(), comment="threads owning elements"))
        module.add(SCBranchExecZ(endLabel.getLabelName()))
        module.add(VSubU32(vgpr(_V_ID), vgpr(_V_ID), _s("IdAdjust")))
        self._vectorDivide(module, _V_IDX1, _V_IDX0, _V_ID, "NumVec0", "RcpNumVec0")
        module.add(VLShiftLeftB32(vgpr(_V_IDX0), self.logVw, vgpr(_V_IDX0), comment="index 0"))
        self._vectorDivide(module, _V_IDX2, _V_IDX1, _V_IDX1, "Size1J", "RcpSize1J")

    def _linearOffset(self, module, vDst: int, stride1: str, stride2: str, bpe: int):
        """vDst = (IDX0 + IDX1 * stride1 + IDX2 * stride2) * bpe."""
        t = vgpr(_V_TMP)
        module.add(VMulLOU32(vgpr(vDst), vgpr(_V_IDX1), _s(stride1)))
        module.add(VMulLOU32(t, vgpr(_V_IDX2), _s(stride2)))
        module.add(VAddU32(vgpr(vDst), vgpr(vDst), t))
        module.add(VAddU32(vgpr(vDst), vgpr(vDst), vgpr(_V_IDX0)))
        module.add(VLShiftLeftB32(vgpr(vDst), bpe.bit_length() - 1, vgpr(vDst)))

    def _offsets(self, module):
        G = self.spec.gsu
        self._linearOffset(module, self.vOffW, "StrideW1J", "StrideWK", 4)
        # Slice stride of W: 1 + (size0-1) + (size1-1)*strideW1J + (sizeK-1)*strideWK elements.
        module.add(SSubU32(_s("Tmp"), _s("Size1J"), 1))
        module.add(SMulI32(_s("Tmp"), _s("Tmp"), _s("StrideW1J")))
        module.add(SSubU32(_s("Tmp+1"), _s("SizeK"), 1))
        module.add(SMulI32(_s("Tmp+1"), _s("Tmp+1"), _s("StrideWK")))
        module.add(SAddU32(_s("Tmp"), _s("Tmp"), _s("Tmp+1")))
        module.add(SAddU32(_s("Tmp"), _s("Tmp"), _s("Size0I")))
        module.add(SLShiftLeftB32(_s("SliceBytes"), 2, _s("Tmp"), comment="bytes per GSU slice"))
        module.add(SMulI32(_s("BatchBytes"), _s("SliceBytes"), G))
        module.add(SMulI32(_s("RecordsW"), _s("SliceBytes"), _s("GSU"), comment="W bytes"))
        self._srdInit(module, "SrdW", "AddressW", "RecordsW")

    def _sumSlices(self, module):
        G, vw = self.spec.gsu, self.spec.vw
        # Issue the first G slices as early as possible; D and C offsets are only
        # needed by the epilogue and are computed while the loads are in flight.
        for g in range(G):
            if g:
                module.add(VAddU32(vgpr(self.vOffW + g), _s("SliceBytes"), vgpr(self.vOffW + g - 1)))
            self._loadSlice(module, g)
        self._linearOffset(module, self.vOffD, "StrideD1J", "StrideDKEff", self.destBpe)
        self._linearOffset(module, self.vOffC, "StrideC1J", "StrideCKEff", self.destBpe)
        for i in range(vw):
            module.add(VMovB32(vgpr(self.vAcc + i), 0))
        if self.spec.unrollOnly:
            for g in range(G):
                module.add(SWaitCnt(vlcnt=G - 1 - g))
                self._addSlice(module, g)
            return
        # While G more slices remain: consume each slice and reload its registers.
        loop = Label("GSULoop", "")
        loopEnd = Label("GSULoopEnd", "")
        tail = Label("GSUTail", "")
        done = Label("GSUSumEnd", "")
        module.add(SSubU32(_s("GSURemain"), _s("GSU"), G, comment="slices after the first G"))
        module.add(loop)
        module.add(SCmpLtI32(_s("GSURemain"), G))
        module.add(SCBranchSCC1(loopEnd.getLabelName()))
        module.add(SSubU32(_s("GSURemain"), _s("GSURemain"), G))
        self._advanceSrdW(module)
        for g in range(G):
            module.add(SWaitCnt(vlcnt=G - 1, comment="slice %u" % g))
            self._addSlice(module, g)
            self._loadSlice(module, g)
        module.add(SBranch(loop.getLabelName()))
        module.add(loopEnd)
        module.add(SCmpGtI32(_s("GSURemain"), 0))
        module.add(SCBranchSCC1(tail.getLabelName()))
        # No slices left past the last batch: the common path falls through.
        for g in range(G):
            module.add(SWaitCnt(vlcnt=G - 1 - g))
            self._addSlice(module, g)
        module.add(SBranch(done.getLabelName()))
        # 0 < r < G slices left: one case per r, like the HIP kernel's switch, so
        # the r reloads overlap the sums of the last batch and every wait is exact.
        module.add(tail)
        self._advanceSrdW(module)
        cases = [Label("GSUTail_%u" % r, "") for r in range(1, G)]
        for r in range(1, G):
            module.add(SCmpEQU32(_s("GSURemain"), r))
            module.add(SCBranchSCC1(cases[r - 1].getLabelName()))
        for r in range(1, G):
            module.add(cases[r - 1])
            for g in range(G):
                # Newer than slice g: the G-1-g older-batch loads after it and min(g, r) reloads.
                module.add(SWaitCnt(vlcnt=G - 1 - g + min(g, r)))
                self._addSlice(module, g)
                if g < r:
                    self._loadSlice(module, g)
            for g in range(r):
                module.add(SWaitCnt(vlcnt=r - 1 - g))
                self._addSlice(module, g)
            if r < G - 1:
                module.add(SBranch(done.getLabelName()))
        module.add(done)

    def _epilogue(self, module):
        vw = self.spec.vw
        for i in range(vw):
            module.add(VMulF32(vgpr(self.vAcc + i), _s("Alpha"), vgpr(self.vAcc + i), comment="alpha"))
        betaEnd = Label("BetaEnd", "")
        module.add(SAndB32(_s("Tmp"), _s("Beta"), "0x7fffffff"))
        module.add(SCmpEQU32(_s("Tmp"), 0, comment="beta == 0 ?"))
        module.add(SCBranchSCC1(betaEnd.getLabelName()))
        self._srdInit(module, "SrdC", "AddressC", 0xFFFFFFFE)
        load = {1: BufferLoadU16, 2: BufferLoadB32, 4: BufferLoadB64}[vw]
        module.add(load(dst=vgpr(self.vCD, max(1, vw // 2)), vaddr=vgpr(self.vOffC),
                        saddr=_s("SrdC", 4), soffset=0, mubuf=MUBUFModifiers(offen=True), comment="C"))
        module.add(SWaitCnt(vlcnt=0))
        t = vgpr(_V_TMP)
        for i in range(vw):
            packed = vgpr(self.vCD + i // 2)
            if i % 2 == 0:
                module.add(VLShiftLeftB32(t, 16, packed, comment="bf16 -> f32"))
            else:
                module.add(VAndB32(t, "0xffff0000", packed, comment="bf16 -> f32"))
            module.add(VFmaF32(vgpr(self.vAcc + i), _s("Beta"), t, vgpr(self.vAcc + i), comment="+= beta * C"))
        module.add(betaEnd)
        for j in range(max(1, vw // 2)):
            hi = self.vAcc + 2 * j + 1 if vw > 1 else self.vAcc
            module.add(VCvtPkF32toBF16(vgpr(self.vCD + j), vgpr(self.vAcc + 2 * j), vgpr(hi)))
        self._srdInit(module, "SrdD", "AddressD", 0xFFFFFFFE)
        store = {1: BufferStoreB16, 2: BufferStoreB32, 4: BufferStoreB64}[vw]
        module.add(store(src=vgpr(self.vCD, max(1, vw // 2)), vaddr=vgpr(self.vOffD),
                         saddr=_s("SrdD", 4), soffset=0, mubuf=MUBUFModifiers(offen=True), comment="D"))

    def generate(self) -> str:
        spec = self.spec
        ti = rocIsa.getInstance()
        ti.setKernel(spec.isa, WAVEFRONT_SIZE)

        module = Module(spec.kernelName)
        module.add(ValueSet("Srd127_96", SrdUpperValue(spec.isa).getValue(), format=1))
        for name, idx, _ in _SGPRS:
            module.add(ValueSet("sgpr" + name, idx))
        endLabel = Label("KernelEnd", "")
        self._prologue(module)
        self._setupBatch(module, endLabel)
        self._threadIndices(module, endLabel)
        self._offsets(module)
        self._sumSlices(module)
        self._epilogue(module)
        module.add(endLabel)
        module.add(SEndpgm())

        text = ".amdhsa_code_object_version 6\n"
        text += str(self._signature())
        text += str(module)
        return text
