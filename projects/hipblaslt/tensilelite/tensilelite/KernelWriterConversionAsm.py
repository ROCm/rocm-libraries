# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Assembly writer for the MultipleBuffer PostGSU (output conversion) kernels.

The kernels are drop-in replacements for the HIP ones KernelWriterConversion
emits: same name, same kernel arguments (the packed argument struct followed by
batch_mode, additionalPaddingPerBatch, batchOffsetD and batchOffsetC; or for
grouped gemm wiTablePtr, deviceUserArgsPtr, argsPtr and gemm_count), and the
same launch the host computes in ContractionSolution::generateOutputConversionCall:
a 1D grid of workgroups of up to 256 threads, each thread owning VW consecutive
elements along index 0. The host picks the workgroup size per launch: the kernels
read it from the hidden kernel argument hidden_group_size_x (as the HIP kernels
do), or, where that lies past the preloaded arguments, from the bits [31:16] of
batch_mode, where the host puts it for the solutions with assembly PostGSU kernels
(globalSplitUPGR above 16). Each pointer-array batch and each grouped gemm takes whole
workgroups, so the batch or gemm is found once per workgroup in scalar code.

As the GEMM kernels with PreloadKernArgs, the kernels take their arguments in
SGPRs preloaded by the hardware (dword i in s[2 + i], up to _PRELOAD_DWORDS),
where the toolchain supports it; the arguments past them are the pointer-array
batch offsets, which that branch loads, as the GEMM kernels' general batch does.

Each thread sums the GSU slices of the workspace W for its elements, then runs
the epilogue. A PostGSU<G> kernel loads G slices and relies on the buffer range
check to read zero past the runtime gsu; the PostGSU16 kernel and the largest
one, PostGSU<GlobalSplitUPGR of the solution> (globalSplitUPGR), reload G slices
at a time while at least G remain, then the remainder, like the HIP one.

The epilogue has two parts so that the summation decides when they run:
prepare (from the element indices: the D, C, bias and ScaleAlphaVec offsets,
and the loads that do not need the sum) and apply (on the VW sums: alpha,
ScaleAlphaVec, beta*C, bias, activation, conversion and the store of D), in the
order of KernelWriterConversion.kernelBody.

Element indices are 32-bit, as the HIP kernels' buffer offsets are.
"""

import functools
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from rocisa import rocIsa
from rocisa.code import Label, Module, SignatureBase, SrdUpperValue, ValueSet
from rocisa.container import VCC, GLOBALModifiers, HWRegContainer, MUBUFModifiers, sgpr, vgpr
from rocisa.enum import CacheScope, TemporalHint
from rocisa.enum import SignatureValueKind as SVK
from rocisa.instruction import (
    BufferLoadB128, BufferLoadB32, BufferLoadB64, BufferLoadU16,
    BufferStoreB16, BufferStoreB32, BufferStoreB64, GlobalPrefetchB8,
    SAddCU32, SAddU32, SAndB32, SAndSaveExecB32, SBranch, SCBranchExecZ, SCBranchSCC0,
    SCBranchSCC1, SCmpEQU32, SCmpGeU32, SCmpGtI32, SCmpLgU32, SCmpLgU64, SCmpLtI32, SCmpLtU32,
    SCSelectB32, SEndpgm, SLShiftLeftB32, SLShiftRightB32, SLoadB128, SLoadB256, SLoadB32,
    SLoadB512, SLoadB64, SMovB32, SMovB64, SMulHIU32, SMulI32, SOrB32, SSetRegIMM32B32, SSubU32,
    SWaitCnt,
    VAddF32, VAddPKF32, VAddU32, VAndB32, VCmpGEU32, VCmpLtU32, VCndMaskB32, VCvtF32toU32,
    VCvtPkF32toBF16, VCvtU32toF32, VFmaF32, VLShiftLeftB32, VMovB32, VMulF32, VMulHIU32,
    VMulLOU32, VNop, VReadfirstlaneB32, VRcpIFlagF32, VSubU32,
)

from .Activation import ActivationModule, ActivationType
from .Common import IsaVersion
from .Common.GlobalParameters import globalParameters, internalParameters
from .Common.DataType import DataType
from .Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar
from .CustomKernels import supportsUserSgprKernargPreload
from .Toolchain.Component import get_rocm_version

# Largest workgroup size the host launches (ContractionSolution::generateOutputConversionCall).
NUM_THREADS = 256
WAVEFRONT_SIZE = 32
# Range of a buffer whose size is unknown, as the HIP kernels' buffer_load/store default.
_UNBOUNDED_RECORDS = 0xFFFFFFFE
# Slices addressed through one W descriptor (one offset VGPR each); more slices
# per batch use further descriptors, each SLICES_PER_SRD slices further on.
_SLICES_PER_SRD = 16
# Largest s_wait_loadcnt: a wave never has more loads in flight.
_MAX_LOADCNT = 63
# VGPRs per wave such that the 8 waves of a workgroup fit in one CU (4 SIMDs of
# 1024 VGPRs); past 256, rocisa switches the high bits with s_set_vgpr_msb.
_MAX_VGPRS = 512
# Kernel argument dwords the hardware preloads to s[2:31] (gfx1250: 32 user SGPRs,
# the first two the kernel argument pointer).
_PRELOAD_DWORDS = 30

# ISAs this writer emits for. Other ISAs keep the HIP kernels.
SUPPORTED_ISAS = frozenset({(12, 5, 0)})
# GlobalSplitUPGR where the PostGSU kernels are assembly: PostGSU32 (one batch of 32
# slices) and PostGSU64 (batches of 64) follow PostGSU16, in assembly only.
ASM_GLOBAL_SPLIT_U_PGR = 64


def supportsProblemType(problemType) -> bool:
    """Whether the assembly writer covers a conversion kernel's problem type.

    A single-precision workspace with a bf16 destination, and of the epilogue
    options only a bias of index 0 (f32 or bf16), ScaleAlphaVec of index 0
    without the device scalar alpha, and the hipblaslt_all activation computed in
    f32. Every other variant keeps its HIP kernel. For a conversion object, whose
    problem type names one bias type, see supportsBiasDataType too. The problem type
    may be a ProblemType or the state of one, with its data types as enum values.
    """
    pt = problemType
    if pt["UseE"] or pt["UseScaleAB"] or pt["UseScaleCD"] or pt["UseGateResidual"] or pt["Gradient"]:
        return False
    if pt["UseBias"] not in (0, 1):
        return False
    if pt["UseScaleAlphaVec"] not in (0, 1) or scaleAlphaSupportsDeviceScalar(pt["UseScaleAlphaVec"]):
        return False
    if pt["ActivationType"] != "none" and \
       (pt["ActivationType"] != "hipblaslt_all" or not DataType(pt["ActivationComputeDataType"]).isSingle()):
        return False
    dataType = DataType(pt["DataType"])
    if dataType.isInt8() or dataType.isInt32() or dataType.isDouble() or dataType.isComplex():
        return False
    if not DataType(pt["ComputeDataType"]).isSingle() or not DataType(pt["DestDataType"]).isBFloat16():
        return False
    if not pt["StridedBatched"] or pt["NumIndicesC"] != 3 or pt["UseInitialStridesCD"]:
        return False
    if pt.get("StochasticRounding", False):
        return False
    return True


def supportsBiasDataType(dataType) -> bool:
    dataType = DataType(dataType)
    return dataType.isSingle() or dataType.isBFloat16()


def conversionIsAssembly(problemType) -> bool:
    """Whether the PostGSU<n> kernels, n > 1, of a conversion object (whose problem type
    names one bias type, BiasDataType) are assembly on SUPPORTED_ISAS, PostGSU32 and
    PostGSU64 included. It depends on the object alone, not on the BiasDataTypeList of
    the solution: helper objects of one name are shared by solutions of other lists."""
    if globalParameters["PostGSUKernelLanguage"] != "Assembly" or not supportsProblemType(problemType):
        return False
    return not problemType["UseBias"] or supportsBiasDataType(problemType["BiasDataType"])


def asmGlobalSplitUPGR(problemType) -> int:
    """The largest PostGSU<G> the host names for a problem type on the assembly ISAs: 64
    when PostGSUKernelLanguage is Assembly and every PostGSU kernel of the problem type
    (each bias type) is assembly, else GlobalSplitUPGR."""
    default = internalParameters["GlobalSplitUPGR"]
    if globalParameters["PostGSUKernelLanguage"] != "Assembly" or not supportsProblemType(problemType):
        return default
    if problemType["UseBias"] and not all(supportsBiasDataType(t) for t in problemType["BiasDataTypeList"]):
        return default
    return ASM_GLOBAL_SPLIT_U_PGR


def globalSplitUPGR(problemType, isa) -> int:
    """GlobalSplitUPGR of a solution: the largest PostGSU<G> its host names."""
    if tuple(isa) in SUPPORTED_ISAS:
        return asmGlobalSplitUPGR(problemType)
    return internalParameters["GlobalSplitUPGR"]


def hasMultipleBufferPostGsuKernels(solution) -> bool:
    """Whether the PostGSU kernels of a solution are the MultipleBuffer PostGSU<n>, n > 1
    (KernelHelperNaming.initConversionKernelObjects), the ones that may be assembly.
    SingleBuffer's is PostGSU1, a HIP kernel; AtomicDest, and MultipleBufferSingleKernel
    without AdaptiveGemmGSUA, have none."""
    algorithm = solution.get("GlobalSplitUAlgorithm")
    if algorithm == "MultipleBufferSingleKernel":
        return solution.get("AdaptiveGemmGSUA", 0) != 0
    return algorithm not in (None, "SingleBuffer", "AtomicDest")


def solutionGlobalSplitUPGR(state) -> int:
    """globalSplitUPGR of a solution state. GlobalSplitUPGR unless its PostGSU kernels
    are the MultipleBuffer ones (the host passes the workgroup size in batch_mode to a
    solution with a larger one, which a HIP kernel would take for a pointer-array
    batch mode), or without its ProblemType or ISA."""
    if "ProblemType" not in state or "ISA" not in state or not hasMultipleBufferPostGsuKernels(state):
        return internalParameters["GlobalSplitUPGR"]
    return globalSplitUPGR(state["ProblemType"], state["ISA"])


@functools.lru_cache(maxsize=None)
def preloadKernArgsSupported() -> bool:
    """Whether the toolchain preloads kernel arguments to SGPRs: the gate of the GEMM
    kernels' PreloadKernArgs (SolutionStructs.Solution), on the ISAs of this writer."""
    try:
        return supportsUserSgprKernargPreload(get_rocm_version())
    except RuntimeError:
        return False


@dataclass(frozen=True)
class PostGSUAsmSpec:
    kernelName: str
    isa: IsaVersion
    vw: int            # elements per thread along index 0
    gsu: int           # slices per load batch: the <G> of PostGSU<G>, or more (see the module doc)
    unrollOnly: bool   # True: one batch of G slices; False: reload batches while G remain
    groupedGemm: bool
    destDataType: DataType
    biasDataType: Optional[DataType] = None   # None: no bias argument
    scaleAlphaVec: bool = False                # ScaleAlphaVec of index 0
    activation: str = "none"                   # "none" or "hipblaslt_all"
    activationGuard: bool = True               # not ActivationNoGuard
    preloadKernArgs: bool = False              # see preloadKernArgsSupported


def _argStruct(spec: PostGSUAsmSpec) -> List[Tuple[str, int, str]]:
    """(SGPR name, bytes, signature value type) of argument_<name>, in the order of
    KernelWriterConversion.functionArgument (and the host's outputConversionCallArgs)."""
    args = [("AddressD", 8, "ptr"), ("AddressW", 8, "ptr"), ("AddressC", 8, "ptr")]
    if spec.biasDataType is not None:
        args.append(("AddressBias", 8, "ptr"))
    if spec.scaleAlphaVec:
        args.append(("AddressScaleAlphaVec", 8, "ptr"))
    args += [("Alpha", 4, "f32"), ("Beta", 4, "f32")]
    if spec.activation != "none":
        # The activation modules read the arguments by these names.
        args += [("activationAlpha", 4, "f32"), ("activationBeta", 4, "f32"), ("ActivationType", 4, "u32")]
    args += [("StrideD1J", 4, "u32"), ("StrideDK", 4, "u32"), ("StrideW1J", 4, "u32"),
             ("StrideWK", 4, "u32"), ("StrideC1J", 4, "u32"), ("StrideCK", 4, "u32")]
    if spec.biasDataType is not None:
        args.append(("StrideBias", 4, "u32"))
    args += [("Size0I", 4, "u32"), ("Size1J", 4, "u32"), ("SizeK", 4, "u32"), ("GSU", 4, "u32")]
    return args


def _kernelArgs(spec: PostGSUAsmSpec) -> List[Tuple[str, int, str]]:
    """The kernel arguments after argument_<name>, with the padding the compiler
    puts before the 8-byte batch offsets."""
    if spec.groupedGemm:
        return [("WiTablePtr", 8, "ptr"), ("DeviceUserArgsPtr", 8, "ptr"), ("ArgsPtr", 8, "ptr"),
                ("GemmCount", 4, "u32")]
    tail = [("BatchMode", 4, "u32"), ("PaddingPerBatch", 4, "u32")]
    if (sum(a[1] for a in _argStruct(spec)) + 8) % 8:
        tail.append(("ArgPadding", 4, "u32"))
    return tail + [("BatchOffsetD", 8, "i64"), ("BatchOffsetC", 8, "i64")]


class _SgprMap:
    """SGPR assignment: a name, a first register and a count."""

    def __init__(self):
        self.regs = []
        self.next = 0

    def add(self, name, count=1, align=1):
        self.next += (-self.next) % align
        self.regs.append((name, self.next, count))
        self.next += count
        return self.regs[-1][1]


_V_SERIAL = 0
_V_ID = 1
_V_TMP = 2           # 2 temporaries
_V_IDX0, _V_IDX1, _V_IDX2 = 4, 5, 6
_V_FIRST_FREE = 7


def _s(name: str, n: int = 1):
    return sgpr(name, n)


def _even(v: int) -> int:
    return v + (v & 1)


class PostGSUAsmWriter:
    """Emits the assembly source of one PostGSU kernel."""

    def __init__(self, spec: PostGSUAsmSpec):
        assert spec.isa in SUPPORTED_ISAS, spec.isa
        assert spec.vw in (1, 2, 4), spec.vw
        assert spec.gsu >= 1, spec.gsu
        assert spec.destDataType.isBFloat16(), spec.destDataType
        assert spec.biasDataType is None or supportsBiasDataType(spec.biasDataType), spec.biasDataType
        assert spec.activation in ("none", "hipblaslt_all"), spec.activation
        self.spec = spec
        self.logVw = spec.vw.bit_length() - 1
        self.destBpe = int(spec.destDataType.numBytes())
        self.hasBias = spec.biasDataType is not None
        self.biasBpe = int(spec.biasDataType.numBytes()) if self.hasBias else 0
        self.hasAct = spec.activation != "none"
        self._layoutSgprs()
        self._layoutVgprs()

    # ------------------------------------------------------------------ layout
    def _layoutSgprs(self):
        spec = self.spec
        m = _SgprMap()
        m.add("KernArgAddress", 2)
        self.structBytes = sum(a[1] for a in _argStruct(spec))
        # The runtime writes hidden_group_size_x where the metadata says: at 12 bytes
        # into the hidden arguments, which start 8-aligned after the explicit ones.
        kernelArgs = _kernelArgs(spec) if spec.groupedGemm else _argStruct(spec) + _kernelArgs(spec)
        self.explicitBytes = sum(a[1] for a in kernelArgs)
        self.groupSizeOffset = self.explicitBytes + (-self.explicitBytes) % 8 + 12
        self.preloadDwords = min(_PRELOAD_DWORDS, (self.groupSizeOffset + 4) // 4) if spec.preloadKernArgs else 0
        if spec.preloadKernArgs:
            # Dword i of the kernel arguments arrives in s[2 + i]; the ones past the
            # preload window are loaded to the registers that follow.
            for name, size, _ in kernelArgs:
                m.add(name, size // 4)
            reserved = 2 + self.preloadDwords
            if spec.groupedGemm:
                # The argument struct, loaded once the gemm is found, over the kernel
                # arguments: by then the search no longer needs them.
                m.next = 4
                self.argBase = m.add("ArgBlock", 0, align=4)
                for name, size, _ in _argStruct(spec):
                    m.add(name, size // 4)
            else:
                self.argBase = 2
            m.next = max(m.next, reserved)
            self.argBytes = self.structBytes if spec.groupedGemm else self.explicitBytes
        else:
            # The argument struct, loaded in place: s_load_b512/b256 need 4-aligned destinations.
            self.argBase = m.add("ArgBlock", 0, align=4)
            argList = _argStruct(spec) + ([] if spec.groupedGemm else _kernelArgs(spec))
            self.argBytes = sum(a[1] for a in argList)
            for name, size, _ in argList:
                m.add(name, size // 4)
            if spec.groupedGemm:
                # The kernel's own arguments; the struct comes from argsPtr.
                m.add("GGArgs", 0, align=4)
                for name, size, _ in _kernelArgs(spec):
                    m.add(name, size // 4)
        for name, count in (("SrdW", 4), ("SrdD", 4), ("SrdC", 4)):
            m.add(name, count, align=4)
        self.numSrdW = -(-spec.gsu // _SLICES_PER_SRD)
        for k in range(1, self.numSrdW):
            m.add("SrdW%u" % k, 4, align=4)
        if self.hasBias:
            m.add("SrdBias", 4, align=4)
        if spec.scaleAlphaVec:
            m.add("SrdScaleAlphaVec", 4, align=4)
        for name in ("WorkGroup0", "SizeMN", "NumVec0", "RcpNumVec0", "RcpSize1J", "Limit",
                     "IdAdjust", "StrideDKEff", "StrideCKEff", "SliceBytes", "BatchBytes",
                     "GSURemain", "SavedExec", "Batch", "IdBase", "RecordsW", "Records", "WGSize"):
            m.add(name)
        if self.numSrdW > 1:
            m.add("SrdWBytes")
        if spec.groupedGemm:
            for name in ("GemmLeft", "GemmRight", "GemmMid", "WiLeft", "WiMid", "WiTarget"):
                m.add(name)
        m.add("Tmp", 6, align=2)
        self.sgprs = m.regs
        self.numSgprs = m.next

    def _layoutVgprs(self):
        spec = self.spec
        v = _V_FIRST_FREE
        self.vOffW = v                                 # offsets into W, one per slice of a descriptor
        v += min(spec.gsu, _SLICES_PER_SRD)
        self.vOffD, self.vOffC = v, v + 1
        v += 2
        if self.hasBias:
            self.vOffBias = v
            v += 1
        if spec.scaleAlphaVec:
            self.vOffSav = v
            v += 1
        if self.hasAct:
            self.vActTmp = v
            v += 1
        self.vTemp = _even(v)                          # G x VW loaded workspace values
        if spec.gsu > _SLICES_PER_SRD and spec.vw == 4:
            # Quads must not straddle a 256-VGPR boundary (s_set_vgpr_msb bank).
            self.vTemp += (-self.vTemp) % 4
        self.vAcc = self.vTemp + spec.gsu * spec.vw    # VW sums
        v = _even(self.vAcc + spec.vw)
        self.vCD = v                                   # C on load, packed D on store
        v += 2
        if self.hasBias:
            self.vBias = v                             # VW bias values, as loaded
            v = _even(v + max(1, spec.vw * self.biasBpe // 4))
        if spec.scaleAlphaVec:
            self.vSav = v                              # VW ScaleAlphaVec values
            v = _even(v + spec.vw)
        self.numVgprs = v
        assert self.numVgprs <= _MAX_VGPRS, "%s needs %u VGPRs" % (spec.kernelName, self.numVgprs)
        # Loads prepare issues after the first batch of W slices.
        self.epilogueLoads = 1 + int(self.hasBias) + int(spec.scaleAlphaVec)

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

    def _srdInitIfSet(self, module, srd: str, address: str, comment: str):
        """Descriptor of an optional input: unbounded when the pointer is set, no
        records (loads read zero without touching memory) when it is null."""
        module.add(SCmpLgU64(_s(address, 2), 0, comment=comment))
        module.add(SCSelectB32(_s("Records"), hex(_UNBOUNDED_RECORDS), 0))
        self._srdInit(module, srd, address, "Records")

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

    @staticmethod
    def _loadArgs(module, base: str, firstSgpr: int, nbytes: int, what: str, srcOffset: int = 0):
        """s_load nbytes (a multiple of 4) from base + srcOffset to consecutive SGPRs."""
        loads = {16: SLoadB512, 8: SLoadB256, 4: SLoadB128, 2: SLoadB64, 1: SLoadB32}
        dwords, offset = nbytes // 4, 0
        while dwords:
            n = max(k for k in loads if k <= dwords and (firstSgpr + offset) % min(k, 4) == 0)
            module.add(loads[n](sgpr(firstSgpr + offset, n), _s(base, 2), srcOffset + offset * 4,
                                comment="%s %u..%u" % (what, srcOffset + offset * 4, srcOffset + (offset + n) * 4 - 1)))
            offset += n
            dwords -= n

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
        module.add(load(dst=vgpr(self._temp(g), self.spec.vw), vaddr=vgpr(self.vOffW + g % _SLICES_PER_SRD),
                        saddr=_s(self._srdW(g), 4), soffset=0, mubuf=MUBUFModifiers(offen=True),
                        comment="W slice %u" % g))

    @staticmethod
    def _srdW(g: int) -> str:
        k = g // _SLICES_PER_SRD
        return "SrdW%u" % k if k else "SrdW"

    @staticmethod
    def _waitLoads(module, n: int, comment: str = ""):
        """Wait for all but the newest n loads; a wave never has more than
        _MAX_LOADCNT in flight, so a larger n needs no wait."""
        module.add(SWaitCnt(vlcnt=min(n, _MAX_LOADCNT), comment=comment))

    def _setSrdWGroups(self, module):
        """Descriptors SrdW<k>: SrdW moved on by k * SLICES_PER_SRD slices, with the
        records left past that point (none when gsu ends before it)."""
        for k in range(1, self.numSrdW):
            srd = "SrdW%u" % k
            module.add(SMulI32(_s("Tmp"), _s("SrdWBytes"), k))
            module.add(SAddU32(_s(srd), _s("SrdW"), _s("Tmp")))
            module.add(SAddCU32(_s(srd + "+1"), _s("SrdW+1"), 0))
            module.add(SMovB32(_s(srd + "+3"), "Srd127_96"))
            module.add(SSubU32(_s("Tmp+1"), _s("RecordsW"), _s("Tmp")))
            module.add(SCSelectB32(_s("Tmp+1"), 0, _s("Tmp+1"), comment="no records past gsu"))
            self._srdSetRecords(module, srd, "Tmp+1")

    def _loadVector(self, module, dst: int, nbytes: int, offset: int, srd: str, comment: str):
        load = {2: BufferLoadU16, 4: BufferLoadB32, 8: BufferLoadB64, 16: BufferLoadB128}[nbytes]
        module.add(load(dst=vgpr(dst, max(1, nbytes // 4)), vaddr=vgpr(offset),
                        saddr=_s(srd, 4), soffset=0, mubuf=MUBUFModifiers(offen=True), comment=comment))

    def _bf16ToF32(self, module, dst, packed: int, i: int):
        if i % 2 == 0:
            module.add(VLShiftLeftB32(dst, 16, vgpr(packed + i // 2), comment="bf16 -> f32"))
        else:
            module.add(VAndB32(dst, "0xffff0000", vgpr(packed + i // 2), comment="bf16 -> f32"))

    def _advanceSrdW(self, module):
        module.add(SAddU32(_s("SrdW"), _s("SrdW"), _s("BatchBytes"), comment="next G slices"))
        module.add(SAddCU32(_s("SrdW+1"), _s("SrdW+1"), 0))
        module.add(SSubU32(_s("RecordsW"), _s("RecordsW"), _s("BatchBytes")))
        self._srdSetRecords(module, "SrdW", "RecordsW")
        self._setSrdWGroups(module)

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
                            totalSgprs=self.numSgprs,
                            numSgprPreload=self.preloadDwords)
        args = _kernelArgs(self.spec) if self.spec.groupedGemm \
            else _argStruct(self.spec) + _kernelArgs(self.spec)
        for name, size, vtype in args:
            if vtype == "ptr":
                sig.addArg(name, SVK.SIG_GLOBALBUFFER, "struct", "generic")
            else:
                sig.addArg(name, SVK.SIG_VALUE, vtype)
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
        if self.spec.preloadKernArgs:
            self._preloadPrologue(module)
        else:
            module.add(SLoadB32(_s("WGSize"), _s("KernArgAddress", 2), self.groupSizeOffset,
                                comment="hidden_group_size_x (low 16 bits)"))
            if self.spec.groupedGemm:
                self._loadArgs(module, "KernArgAddress", self._sgpr("WiTablePtr"),
                               sum(a[1] for a in _kernelArgs(self.spec)), "args")
            else:
                self._loadArgs(module, "KernArgAddress", self.argBase, self.argBytes, "args")
            module.add(SWaitCnt(kmcnt=0, comment="kernel args"))
            module.add(SAndB32(_s("WGSize"), _s("WGSize"), "0xffff", comment="threads per workgroup"))
            if not self.spec.groupedGemm:
                module.add(SAndB32(_s("BatchMode"), _s("BatchMode"), "0xffff",
                                   comment="batch mode (the workgroup size may be in [31:16])"))
        if self.spec.groupedGemm:
            self._findGemm(module)
        else:
            module.add(SMulI32(_s("IdBase"), _s("WorkGroup0"), _s("WGSize"), comment="first thread id"))

    def _preloadPrologue(self, module):
        """Preloaded kernel arguments. Past them lie at most the pointer-array batch
        offsets (loaded in _setupBatch) and hidden_group_size_x: then the workgroup size
        comes from batch_mode [31:16], or, if the host left it 0, from a load."""
        names = {}
        for name, size, _ in _kernelArgs(self.spec) if self.spec.groupedGemm else \
                _argStruct(self.spec) + _kernelArgs(self.spec):
            names[name] = size
        offset = 0
        for name, size in names.items():
            if offset + size > self.preloadDwords * 4:
                assert name in ("BatchOffsetD", "BatchOffsetC"), \
                    "%s: %s past the preloaded arguments" % (self.spec.kernelName, name)
            offset += size
        wgDword = self.groupSizeOffset // 4
        if wgDword < self.preloadDwords:
            module.add(SAndB32(_s("WGSize"), sgpr(2 + wgDword), "0xffff",
                               comment="threads per workgroup (preloaded hidden_group_size_x)"))
            if not self.spec.groupedGemm:
                module.add(SAndB32(_s("BatchMode"), _s("BatchMode"), "0xffff",
                                   comment="batch mode (the workgroup size may be in [31:16])"))
            return
        assert not self.spec.groupedGemm
        packed = Label("WorkGroupSizePacked", "")
        module.add(SLShiftRightB32(_s("WGSize"), 16, _s("BatchMode"),
                                   comment="threads per workgroup, from batch_mode [31:16]"))
        module.add(SAndB32(_s("BatchMode"), _s("BatchMode"), "0xffff", comment="batch mode"))
        module.add(SCmpLgU32(_s("WGSize"), 0))
        module.add(SCBranchSCC1(packed.getLabelName()))
        module.add(SLoadB32(_s("WGSize"), _s("KernArgAddress", 2), self.groupSizeOffset,
                            comment="not packed: hidden_group_size_x (low 16 bits)"))
        module.add(SWaitCnt(kmcnt=0, comment="workgroup size"))
        module.add(SAndB32(_s("WGSize"), _s("WGSize"), "0xffff", comment="threads per workgroup"))
        module.add(packed)

    def _sgpr(self, name: str) -> int:
        return next(idx for n, idx, _ in self.sgprs if n == name)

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
        module.add(SMulI32(_s("WiTarget"), _s("WorkGroup0"), _s("WGSize")))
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
        # argsPtr[left - 1]: the argument struct, in the registers the strided
        # kernel loads its own arguments to.
        module.add(SSubU32(_s("Tmp"), _s("GemmLeft"), 1))
        module.add(SMulI32(_s("Tmp"), _s("Tmp"), self.structBytes))
        module.add(SAddU32(_s("Tmp"), _s("ArgsPtr"), _s("Tmp")))
        module.add(SAddCU32(_s("Tmp+1"), _s("ArgsPtr+1"), 0))
        self._loadArgs(module, "Tmp", self.argBase, self.structBytes, "argument struct")
        module.add(SMulI32(_s("IdBase"), _s("WorkGroup0"), _s("WGSize")))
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
        tailBytes = self.explicitBytes - 4 * self.preloadDwords
        if self.preloadDwords and tailBytes > 0:
            # The batch offsets past the preloaded arguments, as the GEMM kernels'
            # general batch loads its batch offsets from the kernel arguments.
            self._loadArgs(module, "KernArgAddress", 2 + self.preloadDwords, tailBytes,
                           "batch offsets past the preloaded arguments", srcOffset=4 * self.preloadDwords)
            module.add(SWaitCnt(kmcnt=0, comment="batch offsets"))
        module.add(SAddU32(_s("Tmp+4"), _s("SizeMN"), _s("PaddingPerBatch"), comment="MN + padding"))
        module.add(SMulI32(_s("Tmp+5"), _s("WorkGroup0"), _s("WGSize")))
        module.add(SLShiftLeftB32(_s("Tmp+5"), logVw, _s("Tmp+5"),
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

    def _linearOffset(self, module, vDst: int, stride1: Optional[str], stride2: str, bpe: int):
        """vDst = (IDX0 + IDX1 * stride1 + IDX2 * stride2) * bpe; no IDX1 term without stride1."""
        t = vgpr(_V_TMP)
        if stride1:
            module.add(VMulLOU32(vgpr(vDst), vgpr(_V_IDX1), _s(stride1)))
            module.add(VMulLOU32(t, vgpr(_V_IDX2), _s(stride2)))
            module.add(VAddU32(vgpr(vDst), vgpr(vDst), t))
        else:
            module.add(VMulLOU32(vgpr(vDst), vgpr(_V_IDX2), _s(stride2)))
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
        if self.numSrdW > 1:
            module.add(SLShiftLeftB32(_s("SrdWBytes"), _SLICES_PER_SRD.bit_length() - 1, _s("SliceBytes"),
                                      comment="bytes per W descriptor"))
            self._setSrdWGroups(module)

    def _sumSlices(self, module):
        G, vw = self.spec.gsu, self.spec.vw
        E = self.epilogueLoads
        # Issue the first G slices as early as possible; the epilogue's preparation
        # (offsets and its own loads) runs while they are in flight.
        for g in range(G):
            if 0 < g < _SLICES_PER_SRD:
                module.add(VAddU32(vgpr(self.vOffW + g), _s("SliceBytes"), vgpr(self.vOffW + g - 1)))
            self._loadSlice(module, g)
        self._prepareEpilogue(module)
        for i in range(vw):
            module.add(VMovB32(vgpr(self.vAcc + i), 0))
        if self.spec.unrollOnly:
            for g in range(G):
                # Newer than slice g: the G-1-g slices after it and the E epilogue loads.
                self._waitLoads(module, G - 1 - g + E)
                self._addSlice(module, g)
            return
        # While G more slices remain: consume each slice and reload its registers.
        # The waits below leave out the E epilogue loads, which are issued after
        # the first batch: where they are still in flight the waits are longer than
        # needed, never shorter.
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
            self._waitLoads(module, G - 1, comment="slice %u" % g)
            self._addSlice(module, g)
            self._loadSlice(module, g)
        module.add(SBranch(loop.getLabelName()))
        module.add(loopEnd)
        module.add(SCmpGtI32(_s("GSURemain"), 0))
        module.add(SCBranchSCC1(tail.getLabelName()))
        # No slices left past the last batch: the common path falls through.
        for g in range(G):
            self._waitLoads(module, G - 1 - g)
            self._addSlice(module, g)
        module.add(SBranch(done.getLabelName()))
        # 0 < r < G slices left: one case per reload count, like the HIP kernel's
        # switch, so the reloads overlap the sums of the last batch. Up to
        # SLICES_PER_SRD slices per batch, a case per r; past that, per r rounded up
        # to a whole descriptor (the slices past gsu read zero), so the cases grow
        # with G, not G^2.
        module.add(tail)
        self._advanceSrdW(module)
        if G <= _SLICES_PER_SRD:
            reloads = list(range(1, G))
        else:
            reloads = list(range(_SLICES_PER_SRD, G, _SLICES_PER_SRD)) + [G]
        cases = [Label("GSUTail_%u" % r, "") for r in reloads]
        for r, case in zip(reloads, cases):
            if G <= _SLICES_PER_SRD:
                module.add(SCmpEQU32(_s("GSURemain"), r))
            else:
                module.add(SCmpLtU32(_s("GSURemain"), r + 1))
            module.add(SCBranchSCC1(case.getLabelName()))
        for r, case in zip(reloads, cases):
            module.add(case)
            for g in range(G):
                # Newer than slice g: the G-1-g older-batch loads after it and min(g, r) reloads.
                self._waitLoads(module, G - 1 - g + min(g, r))
                self._addSlice(module, g)
                if g < r:
                    self._loadSlice(module, g)
            for g in range(r):
                self._waitLoads(module, r - 1 - g)
                self._addSlice(module, g)
            if case is not cases[-1]:
                module.add(SBranch(done.getLabelName()))
        module.add(done)

    # ---------------------------------------------------------------- epilogue
    def _prepareEpilogue(self, module):
        """From the element indices: the offsets of D, C, bias and ScaleAlphaVec, and
        their epilogueLoads loads (C, bias, ScaleAlphaVec), which do not need the sum.
        An input the epilogue does not read (beta == 0, a null pointer) gets a
        descriptor without records, so the number of loads stays fixed."""
        spec, vw = self.spec, self.spec.vw
        self._linearOffset(module, self.vOffD, "StrideD1J", "StrideDKEff", self.destBpe)
        self._linearOffset(module, self.vOffC, "StrideC1J", "StrideCKEff", self.destBpe)
        module.add(SAndB32(_s("Tmp"), _s("Beta"), "0x7fffffff"))
        module.add(SCmpEQU32(_s("Tmp"), 0, comment="C is read only when beta != 0"))
        module.add(SCSelectB32(_s("Records"), 0, hex(_UNBOUNDED_RECORDS)))
        self._srdInit(module, "SrdC", "AddressC", "Records")
        self._loadVector(module, self.vCD, vw * self.destBpe, self.vOffC, "SrdC", "C")
        if self.hasBias:
            # Bias of index 0, per batch: Bias[IDX0 + IDX2 * strideBias].
            self._linearOffset(module, self.vOffBias, None, "StrideBias", self.biasBpe)
            self._srdInitIfSet(module, "SrdBias", "AddressBias", "bias set ?")
            self._loadVector(module, self.vBias, vw * self.biasBpe, self.vOffBias, "SrdBias", "bias")
        if spec.scaleAlphaVec:
            module.add(VLShiftLeftB32(vgpr(self.vOffSav), 2, vgpr(_V_IDX0), comment="ScaleAlphaVec[IDX0]"))
            self._srdInitIfSet(module, "SrdScaleAlphaVec", "AddressScaleAlphaVec", "ScaleAlphaVec set ?")
            self._loadVector(module, self.vSav, vw * 4, self.vOffSav, "SrdScaleAlphaVec", "ScaleAlphaVec")

    def _applyEpilogue(self, module):
        """On the VW sums, in the order of KernelWriterConversion.kernelBody."""
        spec, vw = self.spec, self.spec.vw
        acc = lambda i: vgpr(self.vAcc + i)
        t = vgpr(_V_TMP)
        module.add(SWaitCnt(vlcnt=0, comment="epilogue loads"))
        for i in range(vw):
            module.add(VMulF32(acc(i), _s("Alpha"), acc(i), comment="alpha"))
        if spec.scaleAlphaVec:
            end = Label("ScaleAlphaVecEnd", "")
            module.add(SCmpLgU64(_s("AddressScaleAlphaVec", 2), 0))
            module.add(SCBranchSCC0(end.getLabelName()))
            for i in range(vw):
                module.add(VMulF32(acc(i), vgpr(self.vSav + i), acc(i), comment="*= ScaleAlphaVec"))
            module.add(end)
        betaEnd = Label("BetaEnd", "")
        module.add(SAndB32(_s("Tmp"), _s("Beta"), "0x7fffffff"))
        module.add(SCmpEQU32(_s("Tmp"), 0, comment="beta == 0 ?"))
        module.add(SCBranchSCC1(betaEnd.getLabelName()))
        for i in range(vw):
            self._bf16ToF32(module, t, self.vCD, i)
            module.add(VFmaF32(acc(i), _s("Beta"), t, acc(i), comment="+= beta * C"))
        module.add(betaEnd)
        if self.hasBias:
            end = Label("BiasEnd", "")
            module.add(SCmpLgU64(_s("AddressBias", 2), 0))
            module.add(SCBranchSCC0(end.getLabelName()))
            for i in range(vw):
                if spec.biasDataType.isBFloat16():
                    self._bf16ToF32(module, t, self.vBias, i)
                    module.add(VAddF32(acc(i), acc(i), t, comment="+= bias"))
                else:
                    module.add(VAddF32(acc(i), acc(i), vgpr(self.vBias + i), comment="+= bias"))
            module.add(end)
        if self.hasAct:
            self._activation(module)
        for j in range(max(1, vw // 2)):
            hi = self.vAcc + 2 * j + 1 if vw > 1 else self.vAcc
            module.add(VCvtPkF32toBF16(vgpr(self.vCD + j), vgpr(self.vAcc + 2 * j), vgpr(hi)))
        self._srdInit(module, "SrdD", "AddressD", _UNBOUNDED_RECORDS)
        store = {1: BufferStoreB16, 2: BufferStoreB32, 4: BufferStoreB64}[vw]
        module.add(store(src=vgpr(self.vCD, max(1, vw // 2)), vaddr=vgpr(self.vOffD),
                         saddr=_s("SrdD", 4), soffset=0, mubuf=MUBUFModifiers(offen=True), comment="D"))

    def _activation(self, module):
        """hipblaslt_all: the activation type is a kernel argument, the same for every
        thread, so a scalar branch picks its code, which is the one the GEMM kernels'
        epilogue uses (ActivationModule), applied to each sum in f32."""
        computeType = DataType("S")
        activation = ActivationModule()
        activation.setGuard(self.spec.activationGuard)
        types = [t for t in ActivationType.getEnumStrList(computeType, ActivationType.SupportedBy.HIPBLASLT)
                 if t != "none"]
        end = Label("ActivationEnd", "")
        cases = [Label("Activation_%s" % t, "") for t in types]
        for t, case in zip(types, cases):
            module.add(SCmpEQU32(_s("ActivationType"), ActivationType.getEnumIndex(t), comment=t))
            module.add(SCBranchSCC1(case.getLabelName()))
        module.add(SBranch(end.getLabelName()))
        for t, case in zip(types, cases):
            module.add(case)
            for i in range(self.spec.vw):
                code = activation.getModule(computeType, t, self.vAcc + i, self.vAcc + i)
                module.add(activation.assignGpr(code, self.vActTmp, self._sgpr("Tmp")))
            module.add(SBranch(end.getLabelName()))
        module.add(end)

    def _addGroupSizeArgument(self, signature: str) -> str:
        """The metadata of the hidden argument hidden_group_size_x after the explicit
        ones, and the kernel argument segment grown to hold it."""
        entry = ("      - .offset:          %u\n"
                 "        .size:            2\n"
                 "        .value_kind:      hidden_group_size_x\n" % self.groupSizeOffset)
        anchor = "    .group_segment_fixed_size:"
        assert signature.count(anchor) == 1
        signature = signature.replace(anchor, entry + anchor)
        size = self.groupSizeOffset + 4
        signature, n = re.subn(r"(\.kernarg_segment_size:\s+)\d+", lambda m: m.group(1) + str(size), signature)
        assert n == 1
        return signature

    def generate(self) -> str:
        spec = self.spec
        ti = rocIsa.getInstance()
        ti.setKernel(spec.isa, WAVEFRONT_SIZE)

        module = Module(spec.kernelName)
        module.add(ValueSet("Srd127_96", SrdUpperValue(spec.isa).getValue(), format=1))
        for name, idx, _ in self.sgprs:
            module.add(ValueSet("sgpr" + name, idx))
        endLabel = Label("KernelEnd", "")
        self._prologue(module)
        self._setupBatch(module, endLabel)
        self._threadIndices(module, endLabel)
        self._offsets(module)
        self._sumSlices(module)
        self._applyEpilogue(module)
        module.add(endLabel)
        module.add(SEndpgm())

        text = ".amdhsa_code_object_version 6\n"
        text += self._addGroupSizeArgument(str(self._signature()))
        text += str(module)
        return text
