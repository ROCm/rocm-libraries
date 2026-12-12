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

from ..ExecutionPolicy import isPersistentDataParallel, isStreamK, hasStaticAssignment, hasDynamicAssignment, hasHybridAssignment
from rocisa.code import SignatureBase
from rocisa.enum import SignatureValueKind as SVK
from ..Component import Signature
from ..CustomKernels import magicSizeSemantic
from ..Common import DataDirection
from ..Common.ScaleAlphaVec import scaleAlphaVectorMode
from ..Common import GroupedNativeArgs
from ..Activation import ActivationType
from ..SolutionStructs.Problem import isFusedA2A

from dataclasses import dataclass, field

# Fused GEMM.A2A kernarg segment layout.
#
# When either A2A fusion mode is set, Signature appends a fixed-size segment at
# the tail of the kernarg buffer. These args are kernarg metadata ONLY -- no
# defineSgpr, not counted in numSgprToLoad. Readers take each arg on demand by
# absolute byte offset into a scratch SGPR freed right after use. A WG maps to a
# single dst_rank, so it reads exactly one peer group.
#
# The slot count is a COMPILE-TIME constant, independent of the runtime W.
FUSED_A2A_MAX_RANKS = 8

# The bound below is the wave32 arm's 31, not the wave64 arm's 63: neither this
# constant nor its C++ twin (client/include/FusedA2AKernArg.hpp) knows the wave
# width of the kernel that will consume it, so the only sound bound is the one
# that holds for both arms. 31 is the mask's CEILING, not a recommendation --
# the shipped 8 is the world size this ABI is built for, not a placeholder.
# `raise`, not `assert`: `python -O` strips asserts.
if FUSED_A2A_MAX_RANKS > 31:
    raise ValueError(
        "FUSED_A2A_MAX_RANKS=%d exceeds the %d the DRAIN EXEC mask can encode: the "
        "S_BFM width operand is 5 bits on the wave32 arm and 6 on the wave64 arm, so "
        "a world size of 32 (resp. 64) wraps the width to 0, EXEC becomes empty, the "
        "DRAIN poll never issues, and the barrier is silently skipped -- the epilogue "
        "then reads peer tiles that have not arrived. Re-derive the mask before "
        "raising this, and raise FUSED_A2A_MAX_RANKS in "
        "client/include/FusedA2AKernArg.hpp to match."
        % (FUSED_A2A_MAX_RANKS, 31))

from .SdmaRingEmitter import CURSOR_PAIR_BYTES, FUSED_A2A_PEER_FIELDS, PEER_GROUP_BYTES

FUSED_A2A_LINE_BYTES = 64


def _fusedA2AAlignLine(nbytes):
    return -(-nbytes // FUSED_A2A_LINE_BYTES) * FUSED_A2A_LINE_BYTES


# Counter-block region offsets, twinned with kCursorBytes / kCounter*Offset in
# client/src/DeviceContext.cpp; the flag-block offset and the
# FusedDrain bits with their namesakes in client/include/FusedA2AKernArg.hpp.
# The three leading counter regions are sized by FUSED_A2A_MAX_RANKS rather than
# the runtime W. Each region starts on a 64-byte line; the trailing
# variable-size region gets no tail padding.
FUSED_A2A_CURSOR_BYTES = _fusedA2AAlignLine(FUSED_A2A_MAX_RANKS * CURSOR_PAIR_BYTES)
FUSED_A2A_COUNTER2_OFFSET = FUSED_A2A_CURSOR_BYTES
FUSED_A2A_COUNTER3_OFFSET = _fusedA2AAlignLine(
    FUSED_A2A_COUNTER2_OFFSET + FUSED_A2A_MAX_RANKS * 4)
FUSED_A2A_COUNTER1_OFFSET = _fusedA2AAlignLine(FUSED_A2A_COUNTER3_OFFSET + 4)
FUSED_A2A_OUTBOUND_OFFSET = _fusedA2AAlignLine(FUSED_A2A_MAX_RANKS * 4)
# FusedA2A=A2AGemm layout of the same block: the cursor region is shared, then the
# flag block, then numTokenBlocks block tallies and one grid tally, then the election
# counters, each on the next line past the previous region.
FUSED_A2A_A2AGEMM_FLAG_OFFSET = FUSED_A2A_CURSOR_BYTES
# FusedA2A=A2AGemm layout of a peer's flagPtr block: done[src] is set once rank src
# has finished reading this rank's B.
FUSED_A2A_A2AGEMM_DONE_OFFSET = 0
FUSED_A2A_DRAIN_RECV = 1
FUSED_A2A_DRAIN_SEND = 2
# Bytes of the rank's own block one A2AGemm tail work-group copies.
FUSED_A2A_TAIL_COPY_BYTES = 65536

# (argName, byteSize) in addArg() order. Both the offset map and the segment
# size derive from this one list, so an arg added to the segment cannot reach
# only one of them:
#   peer_<j>_<f>     peer j's pointers, incl. self; field order and group stride
#                    come from SdmaRingEmitter
#   counter_ptr      this device's counter base
#   FusedDrain       runtime drain flag (NOT a compile-time gate)
#   FusedAM          A2A feature-row count (first AM rows PUSH, rest local)
#   FusedNumCu       this device's CU count
#
# One group per peer, so a work-group computes one base and reaches every
# pointer it needs for that peer by immediate offset.
_FUSED_A2A_SEGMENT_ARGS = (
    [("peer_%u_%s" % (j, f), 8)
     for j in range(FUSED_A2A_MAX_RANKS) for f in FUSED_A2A_PEER_FIELDS]
    + [("counter_ptr", 8),
       ("FusedMyRank", 4), ("FusedW", 4), ("FusedDrain", 4), ("FusedAM", 4),
       ("FusedNumCu", 4)])

def fusedA2AKernArgLayout():
    """Return {argName: intra-segment byte offset} for the fused-A2A segment.

    The offsets are relative to the segment base (peer_0_flagPtr == 0). Order and
    sizes MUST match the addArg() sequence in SignatureDefault.__call__.
    """
    layout = {}
    off = 0
    for name, size in _FUSED_A2A_SEGMENT_ARGS:
        layout[name] = off
        off += size
    return layout

FUSED_A2A_SEGMENT_BYTES = sum(size for _, size in _FUSED_A2A_SEGMENT_ARGS)

assert all(fusedA2AKernArgLayout()["peer_%u_%s" % (j, FUSED_A2A_PEER_FIELDS[0])] == j * PEER_GROUP_BYTES
           for j in range(FUSED_A2A_MAX_RANKS)), "peer groups must be contiguous from the segment base"

@dataclass
class UserArgumentsInfo:
    # Common args
    commonArgsNum: int  = 0
    commonArgsSize: int = 0
    # variable related fixed parameters
    alphaMaxSize: int = 16
    alphaMaxRegisterSize: int = field(init=False)
    betaMaxSize: int = 16
    betaMaxRegisterSize: int = field(init=False)
    scaleASize: int = 0
    scaleBSize: int = 0
    scaleCSize: int = 0
    scaleDSize: int = 0
    actMaxSize: int = 4
    actMaxRegisterSize: int = field(init=False)
    # gemm related
    gemmArgumentSize: int = 0
    # Epilogue related
    scaleAlphaVecSize: int = 0
    biasSize: int = 0
    eSize: int = 0
    gateSize: int = 0
    activationSize: int = 0
    factorDimSize: int = 0
    # Total argument size
    totalSize: int = 0

    def __post_init__(self):
        self.alphaMaxRegisterSize = self.alphaMaxSize // 4
        self.betaMaxRegisterSize  = self.betaMaxSize // 4
        self.actMaxRegisterSize   = self.actMaxSize // 4

def getSrcValueType(kernel, isTypeA):
    # special cases for F8 datatypes
    tc='A' if isTypeA else 'B'
    if kernel["ProblemType"]["MacDataType%s"%tc].isAnyFloat8():
        srcValueType = "FP8"
    elif kernel["ProblemType"]["MacDataType%s"%tc].isAnyBFloat8():
        srcValueType = "BF8"
    else:
        srcValueType = kernel["ProblemType"]["DataType%s"%tc].toNameAbbrev().upper()

    srcValueType = srcValueType.lower()
    return srcValueType


def addOccupancyProbeArgs(writer, signature, commonArgsSize):
    """Append the CU-occupancy probe tail args.

    ProbeAddr is 8-byte aligned (the host pads with appendAligned); ProbeEpoch
    and ProbeGrid (the real grid) follow at +8 and +12. probeKernArgOffset is
    relative to KernArgAddress shifted past the common args.
    """
    if signature.offset % 8:
        signature.addArg("ProbePad", SVK.SIG_VALUE, "u32")
    writer.states.probeKernArgOffset = signature.offset - commonArgsSize
    signature.addArg("ProbeAddr",  SVK.SIG_GLOBALBUFFER, "void", "generic")
    signature.addArg("ProbeEpoch", SVK.SIG_VALUE,        "u32")
    signature.addArg("ProbeGrid",  SVK.SIG_VALUE,        "u32")


def addGroupedNativeArgs(signature, mx):
    """Declare 8-byte arguments up to the end of the native grouped argument block
    (Common/GroupedNativeArgs.py): HIP copies only declared arguments into the
    kernarg segment. The host writes the block over them and over the regular
    arguments it overlaps.
    """
    end = GroupedNativeArgs.nativeEnd(mx)
    # SupportGroupedNativeArgs is fixed before the signature exists, so a longer argument
    # list cannot fall back to records here: _supportGroupedNativeArgs must exclude it.
    assert signature.offset <= end, \
        "%s: its arguments end at %u, past the native block at %u" \
        % (signature.name, signature.offset, end)
    if signature.offset % 8:
        signature.addArg("GroupedNativePad", SVK.SIG_VALUE, "u32")
    i = 0
    while signature.offset < end:
        signature.addArg("GroupedNative%u" % i, SVK.SIG_VALUE, "u64")
        i += 1


# Creates kernel header, compatible with code object version 4 and up. V2 and V3 no longer supported.
class SignatureDefault(Signature):

    def __call__(self, writer) -> SignatureBase:
        kernel = writer.states.kernel

        userArgumentsInfo = UserArgumentsInfo()

        # kern arg size
        kernArgReg = 0
        kernArgReg += 3*writer.states.rpga
        # TODO: Check correctness of the following
        kernArgReg += max(1,int(writer.states.bpeA/4)) # alpha
        # TODO: alpha and beta should be computeType
        if kernel["ProblemType"]["UseBeta"]:
            kernArgReg += max(1,int(writer.states.bpeCexternal/4)) # beta
        else:
            kernArgReg += max(1,int(writer.states.bpeCexternal/4)) # reserved even if unused
        kernArgReg += kernel["ProblemType"]["NumIndicesC"] # strides
        kernArgReg += kernel["ProblemType"]["NumIndicesC"] # strides
        kernArgReg += len(kernel["ProblemType"]["IndexAssignmentsA"]) # strides
        kernArgReg += len(kernel["ProblemType"]["IndexAssignmentsB"]) # strides
        if not kernel["ProblemType"]["UseInitialStridesAB"]:
            kernArgReg -= 2 # strides
        if not kernel["ProblemType"]["UseInitialStridesCD"]:
            kernArgReg -= 2 # strides
        kernArgReg += kernel["ProblemType"]["NumIndicesSummation"]
        kernArgReg += kernel["ProblemType"]["NumIndicesC"]
        if writer.debugConfig.debugKernel:
            kernArgReg += writer.states.rpga # debug buffer
        # kernArgBytes = kernArgReg * 4 # bytes/reg

        group_segment_size = kernel["LdsNumBytes"]

        # When modify the size, please also update TENSILE_COMMON_KERNEL_ARGS_SIZE in ContractionSolution.hpp
        userArgumentsInfo.commonArgsNum += 4
        userArgumentsInfo.commonArgsSize = userArgumentsInfo.commonArgsNum * writer.states.bpr

        sgprWgZ = 1 if kernel["ProblemType"]["NumIndicesC"] > 2 else 0
        numSgprToLoad = writer.states.numSgprToLoad + userArgumentsInfo.commonArgsNum
        writer.states.numSgprPreload = min(numSgprToLoad, writer.states.numSgprPreload)
        signature = SignatureBase(kernelName=writer.states.kernelName,
                                    kernArgsVersion=kernel["InternalSupportParams"]["KernArgsVersion"],
                                    codeObjectVersion=kernel["CodeObjectVersion"],
                                    groupSegmentSize=group_segment_size,
                                    sgprWorkGroup=(1, 1, sgprWgZ),
                                    vgprWorkItem=0,
                                    flatWorkGroupSize=(kernel["NumThreads"]),
                                    numSgprPreload=writer.states.numSgprPreload)

       # General Argument info
        signature.addArg(   "Gemm info", SVK.SIG_VALUE, "u32")
        signature.addArg("kernel info0", SVK.SIG_VALUE, "u32")
        signature.addArg("kernel info1", SVK.SIG_VALUE, "u32")
        signature.addArg("numWG",        SVK.SIG_VALUE, "u32")

        srcValueTypeA = getSrcValueType(kernel, True)
        srcValueTypeB = getSrcValueType(kernel, False)
        dstValueType  = kernel["ProblemType"]["DestDataType"].toNameAbbrev()
        cptValueType  = kernel["ProblemType"]["ComputeDataType"].toNameAbbrev()
        biasValueType = "void"
        actValueType  = kernel["ProblemType"]["ActivationComputeDataType"].toNameAbbrev()

        for i in range(0, writer.states.numSgprSizesFree):
            signature.addArg(            "SizesFree%u"%i, SVK.SIG_VALUE,               "u32")
            userArgumentsInfo.gemmArgumentSize += 4

        for i in range(0, writer.states.numSgprSizesSum):
            signature.addArg(             "SizesSum%u"%i, SVK.SIG_VALUE,               "u32")
            userArgumentsInfo.gemmArgumentSize += 4

        if writer.debugConfig.debugKernel:
            signature.addArg("AddressDbg", SVK.SIG_GLOBALBUFFER, "struct", "generic")

        # A/B input buffers
        signature.addArg("A", SVK.SIG_GLOBALBUFFER, srcValueTypeA, "generic")
        if kernel["ProblemType"]["MXBlockA"]:
            signature.addArg("MXSA", SVK.SIG_GLOBALBUFFER, "void", "generic")
        signature.addArg("B", SVK.SIG_GLOBALBUFFER, srcValueTypeB, "generic")
        if kernel["ProblemType"]["MXBlockB"]:
            signature.addArg("MXSB", SVK.SIG_GLOBALBUFFER, "void", "generic")
        userArgumentsInfo.gemmArgumentSize += (8 + 8 + 8 + 8)  # A, B, C, D buffer
        if kernel["ProblemType"]["MXBlockA"]:
            userArgumentsInfo.gemmArgumentSize += 8
        if kernel["ProblemType"]["MXBlockB"]:
            userArgumentsInfo.gemmArgumentSize += 8

        # A/B strides
        for i in range(0, writer.states.a.numSgprStrides):
            signature.addArg(              "strideA%u"%i, SVK.SIG_VALUE,               "u32")
            userArgumentsInfo.gemmArgumentSize += 4

        if kernel["ProblemType"]["MXBlockA"]:
            for i in range(0, writer.states.mxsa.numSgprStrides):
                signature.addArg(          "strideMXSA%u"%i, SVK.SIG_VALUE,            "u32")
                userArgumentsInfo.gemmArgumentSize += 4

        for i in range(0, writer.states.b.numSgprStrides):
            signature.addArg(              "strideB%u"%i, SVK.SIG_VALUE,               "u32")
            userArgumentsInfo.gemmArgumentSize += 4

        if kernel["ProblemType"]["MXBlockB"]:
            for i in range(0, writer.states.mxsb.numSgprStrides):
                signature.addArg(          "strideMXSB%u"%i, SVK.SIG_VALUE,            "u32")
                userArgumentsInfo.gemmArgumentSize += 4

        if kernel["ProblemType"]["Sparse"]:
            for i in range(0, writer.states.m.numSgprStrides):
                signature.addArg(   "strideMetadata%u"%i, SVK.SIG_VALUE,               "u32")

        # metadata buffer
        if kernel["ProblemType"]["Sparse"]:
            signature.addArg("MetaData", SVK.SIG_GLOBALBUFFER, "void" , "generic")

        # StreamKForceDPOnly (SK3 DP-first, gfx1250) never touches the workspace
        # partials/fixup path, so AddressWS/AddressFlags are dead: they are dropped
        # from the SGPR define (KernelWriter.py) and here from the .kd metadata. The
        # host (ContractionSolution.cpp singleCallArgs) matches by not appending
        # ws/Flags under streamKForceDPOnly, so the positional kernarg layout stays
        # consistent host<->device.
        if isStreamK(kernel) and kernel["StreamKAtomic"] == 0 and not isPersistentDataParallel(kernel):
            if kernel["InternalSupportParams"]["KernArgsVersion"] < 3:
                signature.addArg("AddressWS", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
            signature.addArg("AddressFlags", SVK.SIG_GLOBALBUFFER, dstValueType, "generic")

        if isPersistentDataParallel(kernel):
            signature.addArg("ItersPerTile", SVK.SIG_VALUE, "u32")
            signature.addArg("PersistentGrid", SVK.SIG_VALUE, "u32")
            userArgumentsInfo.gemmArgumentSize += 8
        elif hasDynamicAssignment(kernel):
            signature.addArg("ItersPerTile",                       SVK.SIG_VALUE, "u32")
            signature.addArg("TotalItems",                         SVK.SIG_VALUE, "u32")
            signature.addArg("SKTiles",                            SVK.SIG_VALUE, "u32")
            signature.addArg("SKSplit",                            SVK.SIG_VALUE, "u32")
            signature.addArg("SKItersPerWI",                       SVK.SIG_VALUE, "u32")
            signature.addArg("SKGrid",                             SVK.SIG_VALUE, "u32")
            userArgumentsInfo.gemmArgumentSize += 24
        elif hasHybridAssignment(kernel):
            # Hybrid SK3+SK4. The host pushes only the 6 args matching the
            # mode it selected for this launch; the SK4 reader names
            # (TotalItems, SKTiles, SKSplit, SKItersPerWI, SKGrid) are emitted
            # as RegSet aliases (see the SK5 block in KernelWriterAssembly.py)
            # onto the same physical SGPRs as the SK3 primary names
            # (MagicNumberItersPerTile, MagicShiftItersPerTile, SKItersPerWG,
            # skGrid, skTiles) respectively.
            #
            # The mode bit (bit 30 of slot 2) selects the active path. The
            # signature metadata uses SK3 names as the primary kernarg labels
            # because they are what defineSgpr() declares; SK4 names exist
            # only as register aliases.
            signature.addArg("ItersPerTile",                       SVK.SIG_VALUE, "u32")
            signature.addArg("MagicNumberItersPerTile",            SVK.SIG_VALUE, "u32")
            signature.addArg("MagicShiftItersPerTile",             SVK.SIG_VALUE, "u32")
            signature.addArg("SKItersPerWG",                       SVK.SIG_VALUE, "u32")
            signature.addArg("skGrid",                             SVK.SIG_VALUE, "u32")
            signature.addArg("skTiles",                            SVK.SIG_VALUE, "u32")
            userArgumentsInfo.gemmArgumentSize += 24
        elif hasStaticAssignment(kernel):  # SK3 two-tile ABI
            # StreamK args
            signature.addArg("ItersPerTile",                       SVK.SIG_VALUE, "u32")
            signature.addArg("MagicNumberItersPerTile",            SVK.SIG_VALUE, "u32")
            signature.addArg("MagicShiftItersPerTile",             SVK.SIG_VALUE, "u32")
            signature.addArg("SKItersPerWG",                       SVK.SIG_VALUE, "u32")
            userArgumentsInfo.gemmArgumentSize += 16
            signature.addArg("skGrid",                             SVK.SIG_VALUE, "u32")
            signature.addArg("skTiles",                            SVK.SIG_VALUE, "u32")
            userArgumentsInfo.gemmArgumentSize += 8

        # Note: We use packed f16 if alpha and beta are f16
        pack_cptValueType = 'pkf16' if kernel["ProblemType"]["ComputeDataType"].isHalf() else cptValueType
        signature.addArg(   "alpha",        SVK.SIG_VALUE, pack_cptValueType)
        # The beta slot is always present, so the layout does not depend on UseBeta.
        signature.addArg("beta" if kernel["ProblemType"]["UseBeta"] else "betapad",
                                        SVK.SIG_VALUE, pack_cptValueType)

        # ver3 places AddressWS after alpha/beta, see the StreamK block above.
        if isStreamK(kernel) and kernel["StreamKAtomic"] == 0 and not isPersistentDataParallel(kernel) \
           and kernel["InternalSupportParams"]["KernArgsVersion"] >= 3:
            signature.addArg("AddressWS", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")

        # D/C output buffers
        signature.addArg("D", SVK.SIG_GLOBALBUFFER, dstValueType, "generic")
        signature.addArg("C", SVK.SIG_GLOBALBUFFER, dstValueType, "generic")

        # C/D strides
        for i in range(0, writer.states.d.numSgprStrides):
            signature.addArg(              "strideD%u"%i, SVK.SIG_VALUE,               "u32")
            userArgumentsInfo.gemmArgumentSize += 4

        for i in range(0, writer.states.c.numSgprStrides):
            signature.addArg(              "strideC%u"%i, SVK.SIG_VALUE,               "u32")
            userArgumentsInfo.gemmArgumentSize += 4

        for idxChar in kernel["PackedC0IdxChars"][:-1]:
            signature.addArg(magicSizeSemantic("MagicNumberSize", kernel["MagicDivAlg"]) + idxChar,
                             SVK.SIG_VALUE, "u32")
            signature.addArg(magicSizeSemantic("MagicShiftSize", kernel["MagicDivAlg"]) + idxChar,
                             SVK.SIG_VALUE, "u32")

        if isPersistentDataParallel(kernel):
            for idxChar in kernel["PackedC1IdxChars"][:-1]:
                signature.addArg(magicSizeSemantic("MagicNumberSize", kernel["MagicDivAlg"]) + idxChar,
                                 SVK.SIG_VALUE, "u32")
                signature.addArg(magicSizeSemantic("MagicShiftSize", kernel["MagicDivAlg"]) + idxChar,
                                 SVK.SIG_VALUE, "u32")

        # These are fixed sizes
        userArgumentsInfo.gemmArgumentSize += userArgumentsInfo.alphaMaxSize
        userArgumentsInfo.gemmArgumentSize += userArgumentsInfo.betaMaxSize

        if kernel["ExpertSchedulingMode"] > 0 and kernel["ESMRuntimeGate"]:
            signature.addArg( "ESMRuntimeSupported", SVK.SIG_VALUE,               "u32")
            userArgumentsInfo.gemmArgumentSize += 4

        if kernel["ProblemType"]["UseScaleAB"]:
            signature.addArg("AddressScaleA", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
            signature.addArg("AddressScaleB", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
        userArgumentsInfo.scaleASize += 8
        userArgumentsInfo.scaleBSize += 8
        if kernel["ProblemType"]["UseScaleCD"]:
            signature.addArg("AddressScaleC", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
            signature.addArg("AddressScaleD", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
        userArgumentsInfo.scaleCSize += 8
        userArgumentsInfo.scaleDSize += 8

        if kernel["ProblemType"]["UseScaleAlphaVec"]:
            signature.addArg("AddressScaleAlphaVec", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
            if scaleAlphaVectorMode(kernel["ProblemType"]["UseScaleAlphaVec"]) == 3:
                userArgumentsInfo.factorDimSize =4

        userArgumentsInfo.scaleAlphaVecSize += 8

        if writer.states.useBias != DataDirection.NONE:
            signature.addArg("bias", SVK.SIG_GLOBALBUFFER, biasValueType, "generic")  # Note: We append the data in ws_d
            if writer.states.needBiasType:
                signature.addArg("biasType",        SVK.SIG_VALUE,        "u32")
                signature.addArg("StrideBias",      SVK.SIG_VALUE,        "u32")
                if kernel["ProblemType"]["UseBias"] == 3:
                    userArgumentsInfo.factorDimSize = 4
        userArgumentsInfo.biasSize += (8 + 4 + 4)

        if writer.states.useGateResidual:
            signature.addArg("gate",     SVK.SIG_GLOBALBUFFER, srcValueTypeB, "generic")
            signature.addArg("gateType", SVK.SIG_VALUE,        "u32")
            for i in range(0, writer.states.gate.numSgprStrides):
                signature.addArg("strideG%u"%i, SVK.SIG_VALUE, "u32")
        # Gate is not part of the grouped-gemm UserArgs struct (totalSize); it is
        # delivered via the normal kernarg above, so gate adds nothing to totalSize.

        if userArgumentsInfo.factorDimSize == 4:
            signature.addArg("factorDim", SVK.SIG_VALUE, "u32")

        if kernel["ProblemType"]["UseE"]:
            signature.addArg(      "E", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
            for i in range(0, writer.states.e.numSgprStrides):
                signature.addArg("StrideE%u"%i,        SVK.SIG_VALUE,        "u32")
        userArgumentsInfo.eSize += 8
        for i in range(0, writer.states.e.numSgprStrides):
            userArgumentsInfo.eSize += 4

        if ((kernel["ProblemType"]["ActivationType"] != 'none') and kernel["ActivationFused"]):
            if kernel["ProblemType"]["ActivationComputeDataType"].isHalf():
                actValueType = 'pkf16'
            for name in kernel["ProblemType"]["ActivationType"].getAdditionalArgStringList():
                signature.addArg(                   name, SVK.SIG_VALUE,        actValueType)
            if kernel["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all'] :
                signature.addArg(       "activationType", SVK.SIG_VALUE,               "u32")

        # Second D output (OutputPeerD): the distance in bytes from D to the peer D, loaded with
        # the other post-loop arguments. A distance and not an address, so that it is the same
        # for a strided D and for a pointer-array D (where the D argument is the pointer array).
        if kernel["ProblemType"]["OutputPeerD"]:
            signature.addArg("DeltaPeerD", SVK.SIG_VALUE, "i64")

        # TODO- combine one workspace
        if (kernel["ProblemType"]["OutputAmaxD"]):
            signature.addArg(    "AddrAmaxOut", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
            signature.addArg(    "AmaxWS",      SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
            signature.addArg(    "AmaxSync",    SVK.SIG_GLOBALBUFFER, "u32",        "generic")

        if (kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel" or kernel["AdaptiveGemmGSUA"] == 1):
            signature.addArg(    "dstD", SVK.SIG_GLOBALBUFFER, dstValueType, "generic")
            signature.addArg(               "Synchronizer", SVK.SIG_GLOBALBUFFER, cptValueType, "generic")
            signature.addArg(               "GSUSync", SVK.SIG_VALUE,              "u32")

        # Batch offset support for general batched mode (pointer array).
        # Placed at the tail of the kernarg buffer (after the dstD/Synchronizer block)
        # so no later arg is shifted; the host appends them in the same position,
        # after the dstD/Synchronizer/seed block. Record each arg's kernarg byte
        # offset so the assembly loads them from the accurate position rather
        # than re-deriving it.
        #
        # signature.offset counts from the very first arg including the common header.
        # The assembly loads these args with KernArgAddress already advanced past
        # that header by commonArgsSize, so subtract it.
        commonArgsSize = userArgumentsInfo.commonArgsSize
        if not kernel["ProblemType"]["GroupedGemm"]:
            writer.states.batchOffsetDKernArgOffset = signature.offset - commonArgsSize
            signature.addArg("batchOffsetD", SVK.SIG_VALUE, "u64")
            writer.states.batchOffsetCKernArgOffset = signature.offset - commonArgsSize
            signature.addArg("batchOffsetC", SVK.SIG_VALUE, "u64")
            writer.states.batchOffsetAKernArgOffset = signature.offset - commonArgsSize
            signature.addArg("batchOffsetA", SVK.SIG_VALUE, "u64")
            writer.states.batchOffsetBKernArgOffset = signature.offset - commonArgsSize
            signature.addArg("batchOffsetB", SVK.SIG_VALUE, "u64")
            userArgumentsInfo.gemmArgumentSize += 32  # 4 offsets * 8 bytes each

        # Fused GEMM.A2A kernarg metadata; registered LAST so it lands at the
        # tail. See fusedA2AKernArgLayout() for the offset contract.
        if isFusedA2A(kernel["ProblemType"]):
            fusedBase = signature.offset
            for j in range(FUSED_A2A_MAX_RANKS):
                for f in FUSED_A2A_PEER_FIELDS:
                    signature.addArg("peer_%u_%s" % (j, f),
                                     SVK.SIG_GLOBALBUFFER, "void", "generic")
            signature.addArg("counter_ptr",     SVK.SIG_GLOBALBUFFER, "void", "generic")
            signature.addArg("FusedMyRank",       SVK.SIG_VALUE, "u32")
            signature.addArg("FusedW",            SVK.SIG_VALUE, "u32")
            signature.addArg("FusedDrain",        SVK.SIG_VALUE, "u32")
            signature.addArg("FusedAM",           SVK.SIG_VALUE, "u32")
            signature.addArg("FusedNumCu",        SVK.SIG_VALUE, "u32")
            # Publish the segment base. The prologue has already advanced
            # sgprKernArgAddress past the common-args header by commonArgsSize
            # ("Shift common args" in KernelWriterAssembly.py), while these
            # metadata offsets INCLUDE that header -- subtract it once to rebase
            # onto the shifted address. Absolute offset of arg X, relative to
            # that base = fusedA2AKernArgBase + fusedA2AKernArgLayout()[X].
            writer.states.fusedA2AKernArgBase = fusedBase - userArgumentsInfo.commonArgsSize

        if kernel["InternalSupportParams"].get("SupportOccupancyProbe", False):
            addOccupancyProbeArgs(writer, signature, userArgumentsInfo.commonArgsSize)

        if kernel["InternalSupportParams"].get("SupportGroupedNativeArgs", False):
            addGroupedNativeArgs(signature, bool(kernel["ProblemType"]["MXBlockA"]))

        if kernel["ProblemType"]["StochasticRounding"] and not writer.states.asmCaps["v_prng_b32"]:
            writer.states.rndSeedKernArgOffset = signature.offset - commonArgsSize
            signature.addArg("RNDSeed", SVK.SIG_VALUE, "u32")

        activationType = ActivationType("all")
        for name in activationType.getAdditionalArgStringList():
            userArgumentsInfo.activationSize += userArgumentsInfo.actMaxSize
        userArgumentsInfo.activationSize += 4  # Type size

        # Calculate total size
        userArgumentsInfo.totalSize = userArgumentsInfo.gemmArgumentSize + \
                                      userArgumentsInfo.scaleASize + \
                                      userArgumentsInfo.scaleBSize + \
                                      userArgumentsInfo.scaleCSize + \
                                      userArgumentsInfo.scaleDSize + \
                                      userArgumentsInfo.scaleAlphaVecSize + \
                                      userArgumentsInfo.biasSize + \
                                      userArgumentsInfo.factorDimSize + \
                                      userArgumentsInfo.eSize + \
                                      userArgumentsInfo.activationSize + \
                                      userArgumentsInfo.gateSize

        writer.states.userArgsInfo = userArgumentsInfo

        self.addOptConfigComment(signature,
                                tt=[kernel["ThreadTile0"], kernel["ThreadTile1"]],
                                sg=[kernel["SubGroup0"], kernel["SubGroup1"]],
                                vwA=kernel["VectorWidthA"],
                                vwB=kernel["VectorWidthB"],
                                glvwA=kernel["GlobalReadVectorWidthA"],
                                glvwB=kernel["GlobalReadVectorWidthB"],
                                d2lA=kernel["DirectToLdsA"],
                                d2lB=kernel["DirectToLdsB"],
                                useSgprForGRO=kernel["_UseSgprForGRO"])

        return signature

    def addOptConfigComment(self, signature: SignatureBase, tt, sg, vwA, vwB, glvwA, glvwB, d2lA, d2lB, useSgprForGRO):
        signature.addDescriptionTopic("Optimizations and Config:")
        signature.addDescriptionBlock("ThreadTile= %u x %u" % (tt[0], tt[1]) )
        signature.addDescriptionBlock("SubGroup= %u x %u" % (sg[0], sg[1]) )
        signature.addDescriptionBlock("VectorWidthA=%u" % vwA )
        signature.addDescriptionBlock("VectorWidthB=%u" % vwB )
        signature.addDescriptionBlock("GlobalReadVectorWidthA=%u, GlobalReadVectorWidthB=%u" % (glvwA, glvwB) )
        signature.addDescriptionBlock("DirectToLdsA=%s" % d2lA )
        signature.addDescriptionBlock("DirectToLdsB=%s" % d2lB )
        signature.addDescriptionBlock("UseSgprForGRO=%s" % ("True" if useSgprForGRO else "False") )
