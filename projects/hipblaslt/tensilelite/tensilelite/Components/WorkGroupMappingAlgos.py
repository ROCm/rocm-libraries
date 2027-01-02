################################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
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


from ..ExecutionPolicy import isPersistent
from rocisa.code import Module, Label, ValueSet
from rocisa.instruction import SSendMsgRtnB32
from rocisa.container import vgpr, sgpr, SMEMModifiers, replaceHolder, EXEC,\
    VOP3PModifiers, ContinuousRegister
from rocisa.instruction import SAbsI32, SAddCU32, SAddI32, SAddU32, SAndB32, SBarrier, SBfeU32, \
    SBranch, SBfmB32, SCBranchSCC0, SCBranchSCC1, SCMovB32, SCSelectB32, SCSelectB64, SCmpEQU32, SCmpEQU64, SCmpLgU32, \
    SCmpGeI32, SCmpGeU32, SCmpGtI32, SCmpGtU32, SCmpLeU32, SCmpLtU32, SEndpgm, SFf1B32, SFlbitI32B32, \
    SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SLoadB32, SLoadB64, \
    SMaxU32, SMinU32, SMovB32, SMovB64, SMulI32, SNop, SOrB32, SSExtI16toI32, SSleep, SStoreB32, SSubU32, SXorB32, \
    SWaitCnt, VAddF32, VAddF64, VAddPKF16, VAddU32, VLShiftRightB32, VMovB32, VMovB64, VMulF32, VMulF64, \
    VReadfirstlaneB32, VReadlaneB32, VWritelaneB32, VCvtBF16toFP32, VCvtU32toF32, VCvtU32toF64, VRcpIFlagF32, \
    VRcpF64, VCvtF32toU32, VCvtF64toU32, VMulU32U24, VMulLOU32, VSubU32, VCmpXGeU32, VCmpXGtU32, VCmpXEqU32, \
    SMulHIU32, VRcpF32, VCvtI32toF32, VCvtF32toI32, VAdd3U32
from .TileDecode import udiv32
from rocisa.functions import scalarStaticDivideAndRemainder, sMagicDiv2, \
    vectorStaticMultiply, BranchIfNotZero, scalarUInt24DivideAndRemainder, \
    vectorUInt32CeilDivideAndRemainder

from ..Common import roundUp, log2, ceilDivide, clusterEnabled, persistentSpatialCluster
from .FusedA2ALayout import fusedA2AKernArgLayout

def clusterRemapEnabled(kernel):
    """True when ClusterAIDRemap is emitted. Whenever it runs it exits the padded
    work-groups of the rounded-up grid itself, at their remapped position."""
    cs, ck = kernel["ClusterDim"]
    return (clusterEnabled(kernel["ClusterDim"]) and kernel["ClusterAIDMapping"] != -1
            and not isPersistent(kernel) and not len(kernel["SpaceFillingAlgo"])
            and kernel["ProblemType"]["FusedA2A"] != "GemmA2A"
            and not cs & (cs - 1) and not ck & (ck - 1))

def persistentClusterAIDRemap(kernel):
    """True when a persistent StaticGrid kernel runs ClusterAIDRemap on every tile.

    Covers DataParallel and StreamK spatial clusters with power-of-two ClusterDim, as
    clusterRemapEnabled does for dispatched clusters. StreamK remaps the coordinates of
    each cluster block, not its K ranges: every worker sharing a split tile derives the
    same coordinates from its block index. ReuseAcrossPersistent and SpaceFillingAlgo
    kernels keep their own tile order and are not remapped.
    """
    cs, ck = kernel["ClusterDim"]
    return (kernel["ClusterAIDMapping"] == -2
            and persistentSpatialCluster(kernel) and not kernel["ReuseAcrossPersistent"]
            and not len(kernel["SpaceFillingAlgo"])
            and kernel["ProblemType"]["FusedA2A"] != "GemmA2A"
            and not cs & (cs - 1) and not ck & (ck - 1))

def loadClusterXCC(module, dst):
    """dst = Virtual_XCC_ID of the XCC this wave runs on."""
    module.add(SSendMsgRtnB32(dst=sgpr(dst), src=135, comment="MSG_RTN_GET_SE_AID_ID, [19:16] = Virtual_XCC_ID"))
    module.add(SWaitCnt(kmcnt=0, comment="wait SE_AID_ID"))
    module.add(SBfeU32(dst=sgpr(dst), src0=sgpr(dst), src1=hex((4 << 16) | 16), comment="xcc from hardware"))

def loadClusterNumXCC(module, dst, sgprInternalArgs1):
    """dst = X, the XCC count of the compute partition, which the host passes in
    internalArgs1[21:16] to kernels that run ClusterAIDRemap."""
    module.add(SBfeU32(dst=sgpr(dst), src0=sgpr(sgprInternalArgs1), src1=hex((6 << 16) | 16), comment="X = XCCs in the partition [21:16]"))

def loadClusterAIDStart(writer, kernel, sgprCluster, sgprInternalArgs1="WGM"):
    """Store the starting XCC s of the persistent launch in ClusterAIDStart, once per kernel.

    sgprCluster holds this worker's hardware cluster id w, its dispatch order. With strict
    round-robin dispatch over the X XCCs of the partition worker w runs on
    xcc = (w + s) % X, so s = (xcc - w) % X is the same for every worker. See
    ClusterAIDRemap for how each tile uses it.
    """
    module = Module("loadClusterAIDStart")
    if not persistentClusterAIDRemap(kernel):
        return module
    loadClusterXCC(module, "ClusterAIDStart")
    with writer.allocTmpSgpr(3, tag="loadClusterAIDStart") as tmp:
        sX, sQ, sR = range(tmp.idx, tmp.idx + 3)
        # X is 0 when the host does not know the partition; ClusterAIDRemap then skips the AID
        # split and never reads s.
        loadClusterNumXCC(module, sX, sgprInternalArgs1)
        tmpVgpr = writer.vgprPool.checkOutAligned(4, 2, "loadClusterAIDStart_div")
        module.add(scalarUInt24DivideAndRemainder(qReg=sQ, dReg=sgprCluster, divReg=sX, rReg=sR,
                                                  tmpVgprRes=ContinuousRegister(idx=tmpVgpr, size=4),
                                                  wavewidth=kernel["WavefrontSize"], doRemainder=True))
        writer.vgprPool.checkIn(tmpVgpr)
        module.add(SCmpLtU32(src0=sgpr("ClusterAIDStart"), src1=sgpr(sR), comment="xcc < w % X?"))
        module.add(SCSelectB32(dst=sgpr(sQ), src0=sgpr(sX), src1=0))
        module.add(SAddU32(dst=sgpr("ClusterAIDStart"), src0=sgpr("ClusterAIDStart"), src1=sgpr(sQ)))
        module.add(SSubU32(dst=sgpr("ClusterAIDStart"), src0=sgpr("ClusterAIDStart"), src1=sgpr(sR),
                           comment="s = (xcc - worker cluster) % X"))
    return module

def scalarUInt24DivideAndRemainderPair(qReg, dReg, divReg, rReg, tmpVgprRes, wavewidth, doRemainder=True, doQuotient=True):

    module = Module()
    tmpVgpr = tmpVgprRes.idx
    tmpVgpr1 = tmpVgprRes.idx+2
    divRegVgpr = tmpVgprRes.idx+4
    dRegVgpr = tmpVgprRes.idx+5
    module.addComment0("Start of pair-wise integer division. [s%s / s%s, s%s / s%s]"%(str(dReg[0]), str(divReg[0]), str(dReg[1]), str(divReg[1])))
    module.add(VMovB32(dst=vgpr(tmpVgpr), src=sgpr(divReg[0]), comment=""))
    module.add(VWritelaneB32(dst=vgpr(tmpVgpr), src0=sgpr(divReg[1]), src1=1, comment=""))
    module.add(VMovB32(dst=vgpr(tmpVgpr1), src=sgpr(dReg[0]), comment=""))
    module.add(VWritelaneB32(dst=vgpr(tmpVgpr1), src0=sgpr(dReg[1]), src1=1, comment=""))

    module.add(VMovB32(dst=vgpr(divRegVgpr), src=vgpr(tmpVgpr), comment=""))
    module.add(VMovB32(dst=vgpr(dRegVgpr), src=vgpr(tmpVgpr1), comment=""))

    module.add(VCvtU32toF64(dst=vgpr(tmpVgpr,2), src=vgpr(tmpVgpr)))
    module.add(VRcpF64(dst=vgpr(tmpVgpr,2), src=vgpr(tmpVgpr,2)))
    module.add(VCvtU32toF64(dst=vgpr(tmpVgpr1,2), src=vgpr(tmpVgpr1)))
    module.add(VMulF64(dst=vgpr(tmpVgpr,2), src0=vgpr(tmpVgpr,2), src1=vgpr(tmpVgpr1,2)))
    module.add(VCvtF64toU32(dst=vgpr(tmpVgpr), src=vgpr(tmpVgpr,2)))

    module.add(VMulLOU32(dst=vgpr(tmpVgprRes.idx+1), src0=vgpr(tmpVgpr), src1=vgpr(divRegVgpr), comment=""))
    module.add(VSubU32(dst=vgpr(tmpVgpr1), src0=vgpr(dRegVgpr), src1=vgpr(tmpVgprRes.idx+1)))
    module.add(VCmpXGeU32(EXEC(), vgpr(tmpVgpr1), vgpr(divRegVgpr)))
    module.add(VAddU32(dst=vgpr(tmpVgpr), src0=vgpr(tmpVgpr), src1=1))

    if wavewidth == 64:
        module.add(SMovB64(dst=EXEC(), src=-1, comment="reset mask"))
    else:
        module.add(SMovB32(dst=EXEC(), src=-1, comment="reset mask"))

    if doRemainder:
        module.add(VMulLOU32(dst=vgpr(tmpVgprRes.idx+1), src0=vgpr(tmpVgpr), src1=vgpr(divRegVgpr), comment=""))
        module.add(VSubU32(dst=vgpr(tmpVgpr1), src0=vgpr(dRegVgpr), src1=vgpr(tmpVgprRes.idx+1)))

    if doQuotient:
        module.addComment0("Store quotients to [s%u, s%u]"%(qReg[0], qReg[1]))
        module.add(VReadlaneB32(dst=sgpr(qReg[0]), src0=vgpr(tmpVgpr), src1=0, comment=""))
        module.add(VReadlaneB32(dst=sgpr(qReg[1]), src0=vgpr(tmpVgpr), src1=1, comment=""))
    else:
        module.add(SNop(waitState=0, comment=""))

    if doRemainder:
        module.addComment0("Store remainders to [s%u, s%u]"%(rReg[0], rReg[1]))
        module.add(VReadlaneB32(dst=sgpr(rReg[0]), src0=vgpr(tmpVgpr1), src1=0, comment=""))
        module.add(VReadlaneB32(dst=sgpr(rReg[1]), src0=vgpr(tmpVgpr1), src1=1, comment=""))

    module.addComment0("End of pair-wise integer division. [s%s / s%s, s%s / s%s]"%(str(dReg[0]), str(divReg[0]), str(dReg[1]), str(divReg[1])))
    return module

def wgmXCC(writer, kernel, tmpSgprNumWorkGroups):
    ##  WGM sgpr bit layout (StreamK path, WorkGroupMappingXCC == -1):
    ##
    ##   31────22  21──14  13──10  9────0
    ##  ┌──────────┬──────┬──────┬──────────┐
    ##  │  K (10)  │ck(8) │XCC(4)│ WGM(10)  │
    ##  └──────────┴──────┴──────┴──────────┘
    ##
    ##  WGM     [9:0]    Workgroup mapping (signed 10-bit, range -511..511).
    ##  WGMXCC  [13:10]  Number of XCDs (0-15). Mapping skipped when <= 1.
    ##  chunk   [21:14]  Chunk size for chiplet_transform_chunked (0-255).
    ##  K       [31:22]  Split-K factor for K-Coherent reorder (0-1023).
    ##                   K > 1 enables chunked K-Coherent: K-first->K-last
    ##                   conversion runs first, then chiplet_transform_chunked
    ##                   distributes K-last positions across XCDs.
    ##
    module = Module("WGMXCC")
    module.addComment1("remap workgroup to XCCs")

    sgprWGM = "WGM"
    label_skipWGMXCC = Label(label="skip_WGMXCC", comment="skip WGMXCC if no enough WGs to remap")

    if clusterEnabled(kernel["ClusterDim"]):
        # Cluster kernels take their work-group ids from the cluster remap and never run this; emit nothing
        # rather than a block every wave branches over.
        return Module("WGMXCC")
    if(isPersistent(kernel) and kernel["WorkGroupMappingXCC"] == -1):
        SgprWGMXCC    = writer.sgprPool.checkOut(1, tag="wgmXCC_SgprWGMXCC")
        SgprChunkSize = writer.sgprPool.checkOut(1, tag="wgmXCC_SgprChunkSize", preventOverflow=False)
        SgprK         = writer.sgprPool.checkOut(1, tag="wgmXCC_SgprK", preventOverflow=False)
        SgprIndex     = "WorkGroup0"

        module.addComment0("Extract WGMXCC [13:10]")
        module.add(SLShiftRightB32(dst=sgpr(SgprWGMXCC), shiftHex=hex(10), src=sgpr(sgprWGM), comment=""))
        module.add(SAndB32(dst=sgpr(SgprWGMXCC), src0=sgpr(SgprWGMXCC), src1=hex(0xF), comment=""))
        module.add(SCmpGtU32(src0=sgpr(SgprWGMXCC), src1=1, comment="No mapping if WGMXCC <= 1"))
        module.add(SCBranchSCC0(label_skipWGMXCC.getLabelName()))

        module.addComment0("Extract chunk [21:14], K [31:22]")
        module.add(SLShiftRightB32(dst=sgpr(SgprChunkSize), shiftHex=hex(14), src=sgpr(sgprWGM), comment=""))
        module.add(SAndB32(dst=sgpr(SgprChunkSize), src0=sgpr(SgprChunkSize), src1=hex(0xFF), comment=""))
        module.add(SLShiftRightB32(dst=sgpr(SgprK), shiftHex=hex(22), src=sgpr(sgprWGM), comment=""))
        module.add(SAndB32(dst=sgpr(SgprK), src0=sgpr(SgprK), src1=hex(0x3FF), comment=""))

        label_skipChunked = Label(label="skip_chunked", comment="skip chunked remap; fall to contiguous group")
        label_kcoherent   = Label(label="kcoherent", comment="chunked K-Coherent path")

        # Path selection:
        #   chunk <= 1               -> contiguous group only
        #   chunk > 1, K <= 1        -> plain chunked
        #   chunk > 1, K  > 1        -> chunked K-Coherent
        module.addComment0("chunk > 1 required for both plain chunked and K-Coherent")
        module.add(SCmpGtU32(src0=sgpr(SgprChunkSize), src1=1, comment="chunk > 1?"))
        module.add(SCBranchSCC0(label_skipChunked.getLabelName()))
        module.addComment0("chunk > 1: K > 1 -> K-Coherent; else plain chunked")
        module.add(SCmpGtU32(src0=sgpr(SgprK), src1=1, comment="K > 1?"))
        module.add(SCBranchSCC1(label_kcoherent.getLabelName()))
        module.add(chiplet_transform_chunked(writer, kernel, SgprWGMXCC, SgprIndex, tmpSgprNumWorkGroups, SgprChunkSize))
        module.add(SBranch(label_skipWGMXCC.getLabelName()))

        # ---- Chunked K-Coherent path (K > 1) ----
        module.add(label_kcoherent)
        """
        Step 1: K-first -> K-last conversion for the first K*MN WGs.
          K = split_factor (floor division), MN = numWGs / K.
          K*MN <= numWGs; tail WGs (>= K*MN) are identity-mapped.
        Step 2: chiplet_transform_chunked distributes K-last positions across XCDs.

        Use the preloaded tmpSgprNumWorkGroups (== skGrid) for the dividend so we
        avoid waiting on the bulk SMEM load for sgpr[skGrid].
        """
        label_skipKConvert = Label(label="skip_kconvert", comment="tail WG: skip K-first to K-last conversion")

        with writer.allocTmpSgpr(4, 2) as tmpSgprKC:
            sgprMN     = tmpSgprKC.idx
            sgprKval   = tmpSgprKC.idx + 1
            sgprMNval  = tmpSgprKC.idx + 2
            sgprKMN    = tmpSgprKC.idx + 3

            tmpVgpr    = writer.vgprPool.checkOutAligned(6, 2)
            tmpVgprRes = ContinuousRegister(tmpVgpr, 6)

            module.addComment0("Pair divmod: [MN, mn] = [numWGs, WG0] / [K, K], remainders [_, k]")
            module.add(scalarUInt24DivideAndRemainderPair(
                qReg=[sgprMN, sgprMNval],
                dReg=[tmpSgprNumWorkGroups, "WorkGroup0"],
                divReg=[SgprK, SgprK],
                rReg=[sgprKMN, sgprKval],
                tmpVgprRes=tmpVgprRes,
                wavewidth=kernel["WavefrontSize"],
                doRemainder=True))
            writer.vgprPool.checkIn(tmpVgpr)

            module.addComment0("K_MN = K * MN; skip conversion for tail WGs")
            module.add(SMulI32(dst=sgpr(sgprKMN), src0=sgpr(SgprK), src1=sgpr(sgprMN)))
            module.add(SCmpGeU32(src0=sgpr("WorkGroup0"), src1=sgpr(sgprKMN), comment="WorkGroup0 >= K*MN?"))
            module.add(SCBranchSCC1(label_skipKConvert.getLabelName()))

            module.addComment0("WorkGroup0 = mn + MN * k  (K-last position)")
            module.add(SMulI32(dst=sgpr(sgprKval), src0=sgpr(sgprMN), src1=sgpr(sgprKval)))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr(sgprMNval), src1=sgpr(sgprKval)))

        module.add(label_skipKConvert)
        module.addComment0("chiplet_transform_chunked in K-last space")
        module.add(chiplet_transform_chunked(writer, kernel, SgprWGMXCC, SgprIndex, tmpSgprNumWorkGroups, SgprChunkSize))
        module.add(SBranch(label_skipWGMXCC.getLabelName()))

        # ---- Contiguous group path (chunk <= 1) ----
        module.add(label_skipChunked)
        """
        Contiguous group formula:
          x, g   = divmod(old_wg, WGMXCC)
          q, r   = divmod(numWGs, WGMXCC)
          group  = q + (1 if g < r else 0)
          offset = 0 if g < r else r
          new    = x + offset + g * group
        """
        with writer.allocTmpSgpr(6, 2, tag="wgmXCC_tmpSgprRes") as tmpSgprRes:
            SgprX      = tmpSgprRes.idx + 1
            SgprG      = tmpSgprRes.idx + 2
            SgprQ      = tmpSgprRes.idx + 3
            SgprR      = tmpSgprRes.idx + 4
            SgprO      = tmpSgprRes.idx + 5
            # Reuse some sgprs
            tmpSgpr = SgprWGMXCC
            group   = SgprQ

            tmpVgpr     = writer.vgprPool.checkOutAligned(4,2, tag="wgmXCC_tmpVgpr")
            tmpVgprRes  = ContinuousRegister(tmpVgpr, 4)

            module.addComment0("divmod(old_wg, WGMXCC)")
            module.add(scalarUInt24DivideAndRemainder(qReg=SgprX, rReg=SgprG, dReg="WorkGroup0", divReg=SgprWGMXCC, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
            module.addComment0("divmod(numWGs, WGMXCC) -- preloaded tmpSgprNumWorkGroups (== skGrid)")
            module.add(scalarUInt24DivideAndRemainder(qReg=SgprQ, rReg=SgprR, dReg=tmpSgprNumWorkGroups, divReg=SgprWGMXCC, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
            writer.vgprPool.checkIn(tmpVgpr)
            module.add(SCmpLtU32(src0=sgpr(SgprG), src1=sgpr(SgprR)))
            module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=hex(1), src1=hex(0), comment="Select multiplier"))
            module.add(SCSelectB32(dst=sgpr(SgprO), src0=hex(0), src1=sgpr(SgprR), comment="Select remainder"))
            module.add(SAddU32(dst=sgpr(group), src0=sgpr(SgprQ), src1=sgpr(tmpSgpr), comment="Adjust multiplier"))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr(SgprX), src1=sgpr(SgprO)))
            module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(SgprG), src1=sgpr(group)))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr)))

        writer.sgprPool.checkIn(SgprWGMXCC)
        writer.sgprPool.checkIn(SgprChunkSize)
        writer.sgprPool.checkIn(SgprK)
        module.add(label_skipWGMXCC)
    else:
        with writer.allocTmpSgpr(6, 2, tag="wgmXCC_tmpSgprRes2") as tmpSgprRes:
            tmpSgpr      = tmpSgprRes.idx
            tmpSgpr0     = tmpSgpr+1
            tmpSgpr1     = tmpSgpr0+1
            tmpSgpr2     = tmpSgpr1+1
            WGMXCCSgpr   = tmpSgpr2+1
            CU_CountSgpr = WGMXCCSgpr+1

            module.add(SLShiftRightB32(dst=sgpr(WGMXCCSgpr), shiftHex=hex(16), src=sgpr(sgprWGM), comment="Get WGMXCC"))
            module.add(SFf1B32(dst=sgpr(WGMXCCSgpr), src=sgpr(WGMXCCSgpr), comment="Get log(WGMXCC)"))
            module.add(SLShiftRightB32(dst=sgpr(CU_CountSgpr), shiftHex=hex(22), src=sgpr(sgprWGM), comment="Get CU_Count"))

            module.addComment0("remap WGs if WGMXCC > 1 ( log(WGMXCC) > 0 )")
            module.add(SCmpGtI32(src0=sgpr(WGMXCCSgpr), src1=0))
            module.add(SCBranchSCC0(label_skipWGMXCC.getLabelName()))

            module.addComment0("only remap WGs in the range")
            tmpVgpr     = writer.vgprPool.checkOutAligned(4,2, tag="wgmXCC_tmpVgpr2")
            tmpVgprRes  = ContinuousRegister(tmpVgpr, 4)
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr0), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgprNumWorkGroups)))
            module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr0), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgpr0)))
            module.add(SCmpGeU32(src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr0)))
            module.add(SCBranchSCC1(label_skipWGMXCC.getLabelName()))

            label_XCCG_nonzero = Label(label="XCCG_nonzero", comment="")
            module.add(SCmpEQU32(src0=sgpr(CU_CountSgpr), src1=0, comment="CU_Count == 0 ?"))
            module.add(SCBranchSCC0(label_XCCG_nonzero.getLabelName()))

            # CU_count == 0
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr0), shiftHex=sgpr(WGMXCCSgpr), src=sgpr("WorkGroup0")))
            module.add(SBfmB32(dst=sgpr(tmpSgpr1), src0=sgpr(WGMXCCSgpr), src1=0))
            module.add(SAndB32(dst=sgpr(tmpSgpr1), src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr1)))
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr2), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgprNumWorkGroups)))
            module.add(SMulI32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr1), src1=sgpr(tmpSgpr2)))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr(tmpSgpr0), src1=sgpr(tmpSgpr1)))
            module.add(SBranch(label_skipWGMXCC.getLabelName()))

            # CU_count > 0
            module.add(label_XCCG_nonzero)
            module.addComment0("temp0 = (wg//CU_Count)*CU_Count")
            module.add(scalarUInt24DivideAndRemainder(qReg=tmpSgpr0, dReg="WorkGroup0", divReg=CU_CountSgpr, rReg=tmpSgpr1, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
            module.add(SMulI32(dst=sgpr(tmpSgpr0), src0=sgpr(tmpSgpr0), src1=sgpr(CU_CountSgpr)))
            module.addComment0("temp1 = (wg%CU_Count)//WGMXCC")
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr1), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgpr1)))
            module.addComment0("temp0 = temp0 + temp1")
            module.add(SAddU32(dst=sgpr(tmpSgpr0), src0=sgpr(tmpSgpr0), src1=sgpr(tmpSgpr1)))
            module.addComment0("temp1 = (wg%WGMXCC) * ((WGs - (WGs//CU_Count) * CU_Count) if (wg > (WGs//CU_Count) * CU_Count) else CU_Count)//WGMXCC")
            module.add(scalarUInt24DivideAndRemainder(qReg=tmpSgpr1, dReg=tmpSgprNumWorkGroups, divReg=CU_CountSgpr, rReg=-1, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
            module.add(SMulI32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr1), src1=sgpr(CU_CountSgpr)))
            module.add(SSubU32(dst=sgpr(tmpSgpr2), src0=sgpr(tmpSgprNumWorkGroups), src1=sgpr(tmpSgpr1)))
            module.add(SCmpGtU32(src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr1)))
            module.add(SCSelectB32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr2), src1=sgpr(CU_CountSgpr)))
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr1), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgpr1)))
            module.add(SBfmB32(dst=sgpr(tmpSgpr2), src0=sgpr(WGMXCCSgpr), src1=0))
            module.add(SAndB32(dst=sgpr(tmpSgpr2), src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr2)))
            writer.vgprPool.checkIn(tmpVgpr)
            module.add(SMulI32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr1), src1=sgpr(tmpSgpr2)))
            module.addComment0("WorkGroup0 = temp0 + temp1")
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr(tmpSgpr0), src1=sgpr(tmpSgpr1)))

            module.add(label_skipWGMXCC)

    return module

def decodeWGM(kernel, dst, sgprWGM):
    """The signed WorkGroupMapping value packed into the runtime field sgprWGM."""
    module = Module("decodeWGM")
    module.add(SMovB32(dst=sgpr(dst), src=sgpr(sgprWGM), comment="Restore WGM"))
    if(kernel["WorkGroupMappingXCC"] == -1):
        # New bit layout: WGM is in bits [9:0] (10-bit signed, range -511..511).
        # Sign-extend from bit 9: (val & 0x3FF) ^ 0x200 - 0x200
        module.add(SAndB32(dst=sgpr(dst), src0=sgpr(dst), src1=hex(0x3FF), comment="extract bits [9:0]"))
        module.add(SXorB32(dst=sgpr(dst), src0=sgpr(dst), src1=hex(0x200), comment="flip sign bit"))
        module.add(SSubU32(dst=sgpr(dst), src0=sgpr(dst), src1=hex(0x200), comment="sign-extend 10-bit"))
    else:
        module.add(SSExtI16toI32(dst=sgpr(dst), src=sgpr(dst), comment="Restore WGM"))
    return module

################################################################################
# gfx11 DefaultWGM with magic-number divides (wgmRemapMagic).
#
# For a divisor 1 <= d <= 2^16 let fl = floor(log2 d), T = 31 + fl and
# m in [2^T/d, 2^T/d + 4]. Then floor(n*m / 2^T) == n // d for every n < 2^24
# (the dividend bound DefaultWGM's fp64 divides already need): with n = q*d + r,
# n*m/2^T = q + (r + n*e/2^T)/d where 0 <= e = m*d - 2^T <= 4d < 8*2^fl, so
# n*e/2^T < 2^24*8*2^fl/2^(31+fl) < 1 and r + n*e/2^T < d. m <= 2^31 + 4. Evaluated as
#   d >= 2: s_mul_hi_u32(n, m) >> (fl - 1)
#   d >= 1: s_mul_hi_u32(n << 8, m) >> (fl + 7)
# Tests/unit/test_wgm_remap_magic.py checks both exhaustively.
################################################################################

# Persistent SGPRs holding the per-launch state, written once before the tile loop.
WGM_MAGIC_SGPRS = ("WGMMagicW", "WGMMagicMW", "WGMMagicMR", "WGMMagicFullRows", "WGMMagicPack")

def wgmRemapMagic(kernel):
    """gfx11 (ISA 11.x.x) uses the magic remap; other targets keep the fp64 divides.

    SpaceFillingCurveWalk and the cluster remap replace DefaultWGM and keep their own path.
    """
    if "ISA" not in kernel or kernel["ISA"][0] != 11:
        return False
    return not clusterEnabled(kernel["ClusterDim"]) and not len(kernel["SpaceFillingAlgo"])

def wgmRemapMagicPersistent(kernel):
    return wgmRemapMagic(kernel) and isPersistent(kernel)

def wgmMagicNumber(writer, dstM, dstFl, srcD):
    """dstM = m(d) in [2^T/d, 2^T/d + 4], dstFl = floor(log2 d), for 1 <= d <= 2^16.

    For any r = v_rcp_f32(d) within 2^-20 of 1/d, m0 = trunc(2^T * r) is within 2^12 of 2^T/d.
    The residual 2^T - m0*d is exact in int32 (|.| < 2^29), and residual * r is
    within 2^-7 of 2^T/d - m0, so
    m = m0 + trunc(residual * r) + 2 lands in [2^T/d, 2^T/d + 4].
    """
    module = Module("wgmMagicNumber")
    tmpVgpr = writer.vgprPool.checkOut(3, "wgmMagicNumber")
    vM, vR, vT = tmpVgpr, tmpVgpr + 1, tmpVgpr + 2
    with writer.allocTmpSgpr(2, tag="wgmMagicScale") as scale:
        sScale, sLow = scale.idx, scale.idx + 1
        module.add(SFlbitI32B32(dst=sgpr(dstFl), src=sgpr(srcD), comment="clz(d)"))
        module.add(SSubU32(dst=sgpr(dstFl), src0=31, src1=sgpr(dstFl), comment="fl = floor(log2(d))"))
        module.add(SLShiftLeftB32(dst=sgpr(sScale), shiftHex=23, src=sgpr(dstFl)))
        module.add(SAddU32(dst=sgpr(sScale), src0=sgpr(sScale), src1=hex((127 + 31) << 23), comment="2^T as fp32, T = 31+fl"))
        module.add(SCmpEQU32(src0=sgpr(dstFl), src1=0))
        module.add(SCSelectB32(dst=sgpr(sLow), src0=hex(0x80000000), src1=0, comment="2^T mod 2^32"))
        module.add(VCvtU32toF32(dst=vgpr(vT), src=sgpr(srcD)))
        module.add(VRcpF32(dst=vgpr(vR), src=vgpr(vT), comment="r ~ 1/d"))
        module.add(VMulF32(dst=vgpr(vM), src0=sgpr(sScale), src1=vgpr(vR)))
        module.add(VCvtF32toU32(dst=vgpr(vM), src=vgpr(vM), comment="m0 ~ 2^T/d"))
        module.add(VMulLOU32(dst=vgpr(vT), src0=vgpr(vM), src1=sgpr(srcD)))
        module.add(VSubU32(dst=vgpr(vT), src0=sgpr(sLow), src1=vgpr(vT), comment="2^T - m0*d"))
        module.add(VCvtI32toF32(dst=vgpr(vT), src=vgpr(vT)))
        module.add(VMulF32(dst=vgpr(vT), src0=vgpr(vT), src1=vgpr(vR)))
        module.add(VCvtF32toI32(dst=vgpr(vT), src=vgpr(vT), comment="~ 2^T/d - m0"))
        module.add(VAdd3U32(dst=vgpr(vM), src0=vgpr(vM), src1=vgpr(vT), src2=2))
        module.add(VReadfirstlaneB32(dst=sgpr(dstM), src=vgpr(vM), comment="m"))
    writer.vgprPool.checkIn(tmpVgpr)
    return module

def WGMMagicSetup(writer, kernel, sgprWGM, sW, sMW, sFullRows, sPack, sMR, labelSkip=None):
    """Per-launch state of the magic remap.

    sW = signed WGM; for |WGM| > 1 also, with d = |WGM|, A = the banded grid dim and
    h = A % d or d if that is 0 (height of the last band):
      sMW = m(d), sFullRows = A - A % d, sPack = (fl(d)-1) | (fl(h)+7) << 5 | h << 10,
      sMR = m(h). sMR None leaves m(h) and fl(h) to the remap (non-persistent).
    s_lshr_b32 only reads shift[4:0], so sPack is the shift for d as is.
    """
    module = Module("WGMMagicSetup")
    labelEnd = Label(writer.labels.getNameInc("WGMMagicSetupEnd"), "")
    module.add(decodeWGM(kernel, sW, sgprWGM))
    with writer.allocTmpSgpr(4, tag="WGMMagicSetup") as tmp:
        sD, sA, sFl, sT = range(tmp.idx, tmp.idx + 4)
        module.add(SAbsI32(dst=sgpr(sD), src=sgpr(sW), comment="d = |WGM|"))
        module.add(SCmpLeU32(src0=sgpr(sD), src1=1, comment="|WGM| <= 1: no remap"))
        module.add(SCBranchSCC1(labelName=(labelSkip or labelEnd).getLabelName()))
        module.add(SCmpGtI32(src0=sgpr(sW), src1=0, comment="WGM > 0 bands along dim 1"))
        module.add(SCSelectB32(dst=sgpr(sA), src0=sgpr("NumWorkGroups1"), src1=sgpr("NumWorkGroups0"), comment="A"))
        module.add(wgmMagicNumber(writer, sMW, sFl, sD))
        module.add(SSubU32(dst=sgpr(sPack), src0=sgpr(sFl), src1=1, comment="shift for d"))
        module.add(SMulHIU32(dst=sgpr(sT), src0=sgpr(sA), src1=sgpr(sMW)))
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=sgpr(sPack), src=sgpr(sT), comment="A / d"))
        module.add(SMulI32(dst=sgpr(sFullRows), src0=sgpr(sT), src1=sgpr(sD), comment="rows in full bands"))
        module.add(SSubU32(dst=sgpr(sT), src0=sgpr(sA), src1=sgpr(sFullRows), comment="A % d"))
        module.add(SCmpEQU32(src0=sgpr(sT), src1=0))
        module.add(SCSelectB32(dst=sgpr(sT), src0=sgpr(sD), src1=sgpr(sT), comment="h"))
        if sMR is not None:
            module.add(wgmMagicNumber(writer, sMR, sFl, sT))
            module.add(SAddU32(dst=sgpr(sFl), src0=sgpr(sFl), src1=7, comment="shift for h, dividend << 8"))
            module.add(SLShiftLeftB32(dst=sgpr(sFl), shiftHex=5, src=sgpr(sFl)))
            module.add(SOrB32(dst=sgpr(sPack), src0=sgpr(sPack), src1=sgpr(sFl)))
        module.add(SLShiftLeftB32(dst=sgpr(sT), shiftHex=10, src=sgpr(sT)))
        module.add(SOrB32(dst=sgpr(sPack), src0=sgpr(sPack), src1=sgpr(sT), comment="pack"))
    module.add(labelEnd)
    return module

def WGMMagicPersistentSetup(writer, kernel):
    """Hoisted WGMMagicSetup for persistent kernels, run once before the tile loop."""
    if not wgmRemapMagicPersistent(kernel):
        return Module("WGMMagicSetup off")
    sW, sMW, sMR, sFullRows, sPack = WGM_MAGIC_SGPRS
    return WGMMagicSetup(writer, kernel, "WGM", sW, sMW, sFullRows, sPack, sMR)

def _wgmMagicBand(writer, module, sW, sMW, sFullRows, sPack, sMR, first, second, nFirst, positive, labelEnd):
    """One sign of DefaultWGM with magic divides; SALU only unless sMR is None."""
    # sBW holds blockId * WGM, which is -blockId*d for WGM < 0.
    addBW = SAddU32 if positive else SSubU32
    subBW = SSubU32 if positive else SAddU32
    labelLast = Label(writer.labels.getNameInc("WGMMagicLastBand"), "")
    with writer.allocTmpSgpr(4, tag="WGMMagicRemap") as tmp:
        sBW, sSer, sT, sX = range(tmp.idx, tmp.idx + 4)
        module.add(SMulHIU32(dst=sgpr(sBW), src0=sgpr(second), src1=sgpr(sMW)))
        module.add(SLShiftRightB32(dst=sgpr(sBW), shiftHex=sgpr(sPack), src=sgpr(sBW), comment="blockId = %s / d" % second))
        module.add(SMulI32(dst=sgpr(sBW), src0=sgpr(sBW), src1=sgpr(sW), comment="blockId * WGM"))
        module.add(subBW(dst=sgpr(sSer), src0=sgpr(second), src1=sgpr(sBW), comment="%s %% d" % second))
        module.add(SMulI32(dst=sgpr(sSer), src0=sgpr(sSer), src1=sgpr(nFirst)))
        module.add(SAddU32(dst=sgpr(sSer), src0=sgpr(sSer), src1=sgpr(first), comment="wgSerial"))
        module.add(SCmpGeU32(src0=sgpr(second), src1=sgpr(sFullRows), comment="last band?"))
        module.add(SCBranchSCC1(labelName=labelLast.getLabelName()))
        module.add(SMulHIU32(dst=sgpr(first), src0=sgpr(sSer), src1=sgpr(sMW)))
        module.add(SLShiftRightB32(dst=sgpr(first), shiftHex=sgpr(sPack), src=sgpr(first), comment="wgSerial / d"))
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr(first), src1=sgpr(sW)))
        module.add(subBW(dst=sgpr(second), src0=sgpr(sSer), src1=sgpr(sT), comment="wgSerial % d"))
        module.add(addBW(dst=sgpr(second), src0=sgpr(second), src1=sgpr(sBW), comment="+ blockId * d"))
        module.add(SBranch(labelName=labelEnd.getLabelName()))
        module.add(labelLast)
        module.add(SLShiftRightB32(dst=sgpr(sX), shiftHex=10, src=sgpr(sPack), comment="h"))
        if sMR is None:
            with writer.allocTmpSgpr(2, tag="WGMMagicLast") as tmpLast:
                sM, sS = tmpLast.idx, tmpLast.idx + 1
                module.add(wgmMagicNumber(writer, sM, sS, sX))
                module.add(SAddU32(dst=sgpr(sS), src0=sgpr(sS), src1=7, comment="shift for h, dividend << 8"))
                module.add(SLShiftLeftB32(dst=sgpr(sT), shiftHex=8, src=sgpr(sSer)))
                module.add(SMulHIU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sM)))
                module.add(SLShiftRightB32(dst=sgpr(first), shiftHex=sgpr(sS), src=sgpr(sT), comment="wgSerial / h"))
        else:
            module.add(SLShiftLeftB32(dst=sgpr(sT), shiftHex=8, src=sgpr(sSer)))
            module.add(SMulHIU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sMR)))
            module.add(SLShiftRightB32(dst=sgpr(first), shiftHex=5, src=sgpr(sPack), comment="shift for h in [4:0]"))
            module.add(SLShiftRightB32(dst=sgpr(first), shiftHex=sgpr(first), src=sgpr(sT), comment="wgSerial / h"))
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr(first), src1=sgpr(sX)))
        module.add(SSubU32(dst=sgpr(second), src0=sgpr(sSer), src1=sgpr(sT), comment="wgSerial % h"))
        module.add(addBW(dst=sgpr(second), src0=sgpr(second), src1=sgpr(sBW), comment="+ blockId * d"))

def _defaultWGMMagic(writer, kernel, sgprWGM, wg0, wg1):
    module = Module("graWGMCalcMagic")
    module.addComment0("WGM Calculation (magic divides)")
    labelEnd = Label(writer.labels.getNameInc("WGMMagicEnd"), "")
    labelPos = Label(writer.labels.getNameInc("WGMMagicPositive"), "")

    def bands(sW, sMW, sFullRows, sPack, sMR):
        module.add(SCmpGtI32(src0=sgpr(sW), src1=1, comment="WGM > 1 ?"))
        module.add(SCBranchSCC1(labelName=labelPos.getLabelName()))
        if sMR is not None:
            # Non-persistent setup has already skipped |WGM| <= 1.
            module.add(SCmpGeI32(src0=sgpr(sW), src1=-1, comment="|WGM| <= 1 ?"))
            module.add(SCBranchSCC1(labelName=labelEnd.getLabelName()))
        _wgmMagicBand(writer, module, sW, sMW, sFullRows, sPack, sMR, wg1, wg0, "NumWorkGroups1", False, labelEnd)
        module.add(SBranch(labelName=labelEnd.getLabelName()))
        module.add(labelPos)
        _wgmMagicBand(writer, module, sW, sMW, sFullRows, sPack, sMR, wg0, wg1, "NumWorkGroups0", True, labelEnd)

    if isPersistent(kernel):
        sW, sMW, sMR, sFullRows, sPack = WGM_MAGIC_SGPRS
        bands(sW, sMW, sFullRows, sPack, sMR)
    else:
        with writer.allocTmpSgpr(4, tag="WGMMagicState") as st:
            sW, sMW, sFullRows, sPack = range(st.idx, st.idx + 4)
            module.add(WGMMagicSetup(writer, kernel, sgprWGM, sW, sMW, sFullRows, sPack, None, labelSkip=labelEnd))
            bands(sW, sMW, sFullRows, sPack, None)
    module.add(labelEnd)
    return module

def DefaultWGM(writer, kernel, sgprWGM, wg0="WorkGroup0", wg1="WorkGroup1"):
    """Remap the tile coordinates in wg0/wg1 in place.

    ReuseAcrossPersistent passes scratch registers to learn which M-tile a tile
    it has not claimed yet will read; everyone else remaps WorkGroup0/1.
    """
    if wgmRemapMagic(kernel):
        return _defaultWGMMagic(writer, kernel, sgprWGM, wg0, wg1)
    module = Module("graWGMCalc")
    module.addComment0("WGM Calculation")

    if clusterEnabled(kernel["ClusterDim"]):
      # The WG-unit WGM below never runs in a cluster kernel: the cluster remap already ordered the work-groups,
      # and only ClusterAIDRemap applies WGM, in cluster units, with tmpWGM (the decoded, signed WGM) as the band
      # height. So emit just that, and nothing when ClusterAIDRemap is off.
      if clusterRemapEnabled(kernel) or persistentClusterAIDRemap(kernel):
        tmpWGM = writer.sgprPool.checkOut(1, tag="DefaultWGM_tmpWGM")
        module.add(decodeWGM(kernel, tmpWGM, sgprWGM))
        module.add(ClusterAIDRemap(writer, kernel, tmpWGM, sgprWGM))
        writer.sgprPool.checkIn(tmpWGM)
      return module

    # We allocate a temp sgpr and keep sgpr[WGM] untouched.
    tmpWGM = writer.sgprPool.checkOut(1, tag="DefaultWGM_tmpWGM")
    module.add(decodeWGM(kernel, tmpWGM, sgprWGM))

    wgmLabel         = Label(label=writer.labels.getNameInc("WGM"), comment="")
    wgmLabelPositive = Label(label=writer.labels.getNameInc("WGMPositive"), comment="")

    module.add(SCmpGtI32(src0=sgpr(tmpWGM), src1=1, comment="WGM > 1 ?"))
    module.add(SCBranchSCC1(labelName=wgmLabelPositive.getLabelName(), comment="branch if WGM > 1"))
    # Persistent kernels decode a tile every iteration: use the EXEC-free divide
    # (TileDecode.udiv32), which also returns the remainder directly.
    exact = isPersistent(kernel)
    with writer.allocTmpSgprList(nums=[2,1,1], tag="DefaultWGM_tmpSgprInfoList") as tmpSgprInfoList:
        wgmDivisor = tmpSgprInfoList[0].idx
        wgmDivisor2 = tmpSgprInfoList[0].idx + 1
        blockId2 = tmpSgprInfoList[1].idx
        wgSerial2 = tmpSgprInfoList[2].idx
        wgmDivisorMagicNumber = tmpSgprInfoList[0].idx + 1
        wgmAbs = tmpWGM
        tmpVgpr = writer.vgprPool.checkOut(2, "udiv32") if exact else writer.vgprPool.checkOutAligned(4, 2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=4)

        # TODO: Unify this when sgpr is enough
        for wgmType in [True, False]: # Negative/Positive
            if wgmType:
                workgroupFirst = wg1
                workgroupSecond = wg0
                numWorkgroupsFirst = "NumWorkGroups1"
                numWorkgroupsSecond = "NumWorkGroups0"
            else:
                workgroupFirst = wg0
                workgroupSecond = wg1
                numWorkgroupsFirst = "NumWorkGroups0"
                numWorkgroupsSecond = "NumWorkGroups1"

            if not wgmType:
                module.add(wgmLabelPositive)
                module.add(SMovB32(dst=sgpr(wgmAbs), src=sgpr(tmpWGM), comment="WGM"))
            else:
                module.add(SCmpGeI32(src0=sgpr(tmpWGM), src1=0, comment="WGM >= 0 ?"))
                module.add(SCBranchSCC1(labelName=wgmLabel.getLabelName(), comment="branch if WGM >= 0"))
                module.add(SAbsI32(dst=sgpr(wgmAbs), src=sgpr(tmpWGM), comment="abs(WGM)"))
            if exact:
                # Scratch: the divisor pair is not live yet.
                module.add(udiv32(blockId2, wgSerial2, workgroupSecond, wgmAbs, tmpVgpr, wgmDivisor, comment="blockId = %s / WGM" % workgroupSecond))
            else:
                # note this overwrites blockId2+1
                module.add(scalarUInt24DivideAndRemainder(qReg=blockId2, dReg=workgroupSecond, divReg=wgmAbs, rReg=wgSerial2, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
                module.add(SMulI32(dst=sgpr(wgSerial2), src0=sgpr(blockId2), src1=sgpr(wgmAbs), comment="quotient * non-magic divisor"))
                module.add(SSubU32(dst=sgpr(wgSerial2), src0=sgpr(workgroupSecond), src1=sgpr(wgSerial2), comment="%s=remainder"%workgroupSecond))
            module.add(SMulI32(dst=sgpr(wgSerial2), src0=sgpr(wgSerial2), src1=sgpr(numWorkgroupsFirst), comment="(wg1 %% WGM)*%s"%numWorkgroupsFirst))
            module.add(SAddU32(dst=sgpr(wgSerial2), src0=sgpr(wgSerial2), src1=sgpr(workgroupFirst), comment="wgSerial = wg0 + (wg1 %% WGM)*%s"%numWorkgroupsFirst))

            if exact:
                # Scratch: wgSerial already holds the first coordinate, which is rewritten below.
                module.add(udiv32(wgmDivisor, wgmDivisorMagicNumber, numWorkgroupsSecond, wgmAbs, tmpVgpr, workgroupFirst, comment="numFullBlocks = %s / WGM" % numWorkgroupsSecond))
            else:
                module.add(scalarUInt24DivideAndRemainder(qReg=wgmDivisor, dReg=numWorkgroupsSecond, divReg=wgmAbs, rReg=wgSerial2, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
                module.add(SMulI32(dst=sgpr(wgmDivisor2), src0=sgpr(wgmAbs), src1=sgpr(wgmDivisor), comment="quotient * non-magic divisor"))
                module.add(SSubU32(dst=sgpr(wgmDivisorMagicNumber), src0=sgpr(numWorkgroupsSecond), src1=sgpr(wgmDivisor2), comment="%s=remainder"%numWorkgroupsSecond))
            module.add(SCmpEQU32(src0=sgpr(wgmDivisorMagicNumber), src1=0, comment="remainder == 0 ?"))
            module.add(SCMovB32(dst=sgpr(wgmDivisorMagicNumber), src=sgpr(wgmAbs), comment="remainder = WGM if remainder == 0"))

            module.add(SCmpGeU32(src0=sgpr(blockId2), src1=sgpr(wgmDivisor), comment="blockId >= numFullBlocks ?"))
            module.add(SCSelectB32(dst=sgpr(wgmDivisor), src0=sgpr(wgmDivisorMagicNumber), src1=sgpr(wgmAbs)))

            # For WGM >= 1
            # WorkGroup0 = wgSerial2 / wgmDivisor
            # WorkGroup1 = wgSerial2 - (wgmDivisor * WorkGroup0)
            if exact:
                # Scratch: the short-band size was folded into the divisor.
                module.add(udiv32(workgroupFirst, workgroupSecond, wgSerial2, wgmDivisor, tmpVgpr, wgmDivisorMagicNumber, comment="%s = wgSerial / divisor" % workgroupFirst))
            else:
                module.add(scalarUInt24DivideAndRemainder(qReg=workgroupFirst, dReg=wgSerial2, divReg=wgmDivisor, rReg=workgroupSecond, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
                module.add(SMulI32(dst=sgpr(workgroupSecond), src0=sgpr(workgroupFirst), src1=sgpr(wgmDivisor), comment="quotient * non-magic divisor"))
                module.add(SSubU32(dst=sgpr(workgroupSecond), src0=sgpr(wgSerial2), src1=sgpr(workgroupSecond), comment="%s=remainder"%workgroupSecond))
            module.add(SMulI32(dst=sgpr(blockId2), src0=sgpr(blockId2), src1=sgpr(wgmAbs), comment="blockId * WGM"))
            module.add(SAddU32(dst=sgpr(workgroupSecond), src0=sgpr(workgroupSecond), src1=sgpr(blockId2), comment="wg1 += blockId * WGM"))
            if wgmType:
                module.add(SBranch(wgmLabel.getLabelName()))

    module.add(wgmLabel)

    writer.sgprPool.checkIn(tmpWGM)
    tmpVgprRes = None
    writer.vgprPool.checkIn(tmpVgpr)

    return module

def ClusterAIDRemap(writer, kernel, sgprWGM, sgprInternalArgs1):
    """Permute cluster ids so each AID's GL2 serves one contiguous part of the cluster grid.

    The host passes the compute partition's XCC count X in internalArgs1[21:16] and its AID
    count in [31:22] (origami's NUM_XCD and num_l2_domains(); the WGMXCC fields, which
    cluster kernels do not use). With two AIDs, XCCs [0, P) form AID0 and [P, X) AID1, with
    P = ceil(X/2), each AID with its own GL2 (gfx1250 SPX: X = 8, P = 4). Clusters are
    dispatched round-robin over the X XCCs. With ClusterAIDMapping == -2 each cluster reads
    its xcc from MSG_RTN_GET_SE_AID_ID. If the hardware dispatch is strictly round-robin over
    XCCs within the launch, dispatch id c = cx + Cx*cy runs on xcc = (c + s) % X for a fixed
    starting XCC s, so every cluster can compute s = (xcc - c) % X, and the number of AID0
    slots among the dispatch slots [0, n) is f(n) = (n//X)*P + min(n%X, P). With Nc = Cx*Cy:
        B = f(s + Nc) - f(s)          clusters on AID0
        A = f(s + c)  - f(s)          AID0 clusters dispatched before c
        l = A  on AID0,  B + c - A  on AID1
    l is a bijection of [0, Nc): AID0 takes [0, B) and AID1 [B, Nc), each in dispatch order.
    With any other AID count (one AID in DPX/QPX/CPX, 0 when the host does not know the
    partition) there is no split: l = c and B = Nc, so only the WGM order below applies.

    l walks the grid in lines of F clusters along the split dim: split N (both GL2s read all
    of A, B is read once) has lines along cx and steps through cy, split M the other way;
    the split duplicates the smaller operand. With |WGM| <= 1 l is placed row-major in
    these lines, so the AID boundary B may fall inside line q0 = B // F. Peer positions
    inside a cluster are kept, so multicast masks are unaffected.

    Otherwise H = |WGM| bands, in cluster units and as in DefaultWGM, WGM > 0 along cy and
    WGM < 0 along cx. With D = q0*F and E = ceil(B/F)*F, l in [D, E) is line q0, a
    rectangle one line wide, which banding keeps in order, AID0's part first; lines
    [0, q0) and [E/F, S) are each a whole rectangle. Each of the three is banded on its
    own. For a rectangle of Lp clusters along the banded dim and Lq along the other, with
    j = l - (0, D or E), b = j // (H*Lq),
    r = j % (H*Lq), h = min(H, Lp - b*H): p = b*H + r % h, q = r // h. Any W consecutive l
    then cover a (W/H) x H block instead of a 1 x W strip.

    The cluster grid is the launch grid rounded up to ClusterDim: Cx = ceil(tilesM / Cs),
    Cy = ceil(tilesN / Ck). A boundary cluster can move to the interior and back, so
    clusterPadEarlyExit keeps the padded work-groups alive while the remap runs, they exit
    here at their remapped position, and the multicast masks that the prologue reduced to
    the real peers are recomputed for the remapped position.

    Skipped at runtime unless GSU == 1.

    Persistent DataParallel spatial clusters (persistentClusterAIDRemap) remap every tile,
    including the next tile PrefetchAcrossPersistent sets up. ClusterTileMapping leaves
    WorkGroup0/1 = block*C + peer, the position of a dispatched cluster, so c is the block
    index. Worker cluster w processes blocks c = w + W*k for W worker clusters but stays on
    one XCC, so instead of reading it per tile each tile takes xcc = (c + s) % X with s
    stored once (loadClusterAIDStart). Every tile then computes the same s, and l stays a
    bijection for any W; when W % X == 0 that xcc is also the one the tile runs on. Padded
    peers do not exit: like every boundary peer of a persistent block they keep loading
    with their partners, are clamped to the edge tile and skip the store
    (PersistentPhantomTile), now decided at the remapped position. The multicast masks
    are left as they are, since all peers of a persistent block take part.
    """
    module = Module("ClusterAIDRemap")
    cs, ck = kernel["ClusterDim"]
    persistentDP = persistentClusterAIDRemap(kernel)
    if not (clusterRemapEnabled(kernel) or persistentDP):
        return module
    log2cs, log2ck = int(log2(cs)), int(log2(ck))

    module.addComment1("remap clusters onto AIDs: one contiguous part of the cluster grid per GL2")
    labelEnd      = Label(writer.labels.getNameInc("ClusterAIDRemapEnd"), "")
    labelSplitDim = Label(writer.labels.getNameInc("ClusterAIDSplitDim"), "")
    labelSplitM   = Label(writer.labels.getNameInc("ClusterAIDSplitM"), "")
    labelSplitN   = Label(writer.labels.getNameInc("ClusterAIDSplitN"), "")
    labelApply    = Label(writer.labels.getNameInc("ClusterAIDApply"), "")

    # BandN / BandM set up F and S for split N / split M, then both fall into Band
    labelBand   = Label(writer.labels.getNameInc("ClusterAIDBand"), "")
    labelBandN  = Label(writer.labels.getNameInc("ClusterAIDBandN"), "")
    labelBandM  = Label(writer.labels.getNameInc("ClusterAIDBandM"), "")

    # 7 sgprs: l and B are handed from the l computation to the split / band code in sL and sB,
    # the new (cx, cy) to labelApply in sP / sT; each phase reuses the rest by lifetime (below).
    # X and WGM are only known at runtime, so all 7 are always allocated.
    with writer.allocTmpSgpr(7, alignment=1, tag="ClusterAIDRemap") as tmp:
        sCx, sCy, sB, sL, sT, sP, sS = range(tmp.idx, tmp.idx + 7)
        # While l is computed Cx / Cy are dead once c and Nc are known: sJ takes Cx's register,
        # sR (c % X) Cy's, and sQ (P) takes sR's once c % X is consumed.
        sJ, sR, sQ = sCx, sCy, sCy

        tmpVgpr = writer.vgprPool.checkOutAligned(4, 2, "ClusterAIDRemap_div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=4)

        # divide(q, d, div, r): unsigned sgpr division, q = d // div, r = d % div; q may alias d
        # and r may alias div.
        # Uses the 4 tmp vgprs above and is exact only for 24-bit values (cluster counts are far
        # below 2^24); it may clobber SCC, so do not reuse a compare across it.
        def divide(q, d, div, r):
            return scalarUInt24DivideAndRemainder(qReg=q, dReg=d, divReg=div, rReg=r, tmpVgprRes=tmpVgprRes,
                                                  wavewidth=kernel["WavefrontSize"], doRemainder=True)

        # ---- preconditions: otherwise skip the remap and keep the original cluster order ----
        if kernel["GlobalSplitU"] != 0:
            module.add(SAndB32(dst=sgpr(sT), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
            module.add(SCmpEQU32(src0=sgpr(sT), src1=1, comment="GSU == 1?"))
            module.add(SCBranchSCC0(labelName=labelEnd.getLabelName()))
        # Cx / Cy are recomputed from NumWorkGroups0/1 where needed instead of held across the remap.
        def loadClusterGrid():
            module.add(SAddU32(dst=sgpr(sCx), src0=sgpr("NumWorkGroups0"), src1=cs - 1))
            module.add(SLShiftRightB32(dst=sgpr(sCx), shiftHex=hex(log2cs), src=sgpr(sCx), comment="Cx = ceil(tilesM / Cs)"))
            module.add(SAddU32(dst=sgpr(sCy), src0=sgpr("NumWorkGroups1"), src1=ck - 1))
            module.add(SLShiftRightB32(dst=sgpr(sCy), shiftHex=hex(log2ck), src=sgpr(sCy), comment="Cy = ceil(tilesN / Ck)"))

        loadClusterGrid()
        module.add(SMulI32(dst=sgpr(sB), src0=sgpr(sCx), src1=sgpr(sCy), comment="Nc"))

        # ---- dispatch id c of this cluster; keep only the peer position in WorkGroup0/1 ----
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=hex(log2ck), src=sgpr("WorkGroup1"), comment="cy"))
        module.add(SMulI32(dst=sgpr(sL), src0=sgpr(sT), src1=sgpr(sCx)))
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=hex(log2cs), src=sgpr("WorkGroup0"), comment="cx"))
        module.add(SAddU32(dst=sgpr(sL), src0=sgpr(sL), src1=sgpr(sT), comment="c = cx + Cx*cy"))
        module.add(SAndB32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=hex(cs - 1), comment="peer x"))
        module.add(SAndB32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=hex(ck - 1), comment="peer y"))

        # ---- AIDs and XCCs of the partition; without two AIDs keep l = c, B = Nc ----
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=hex(22), src=sgpr(sgprInternalArgs1), comment="AIDs in the partition [31:22]"))
        module.add(SCmpEQU32(src0=sgpr(sT), src1=2, comment="two AIDs?"))
        module.add(SCBranchSCC0(labelName=labelSplitDim.getLabelName()))
        loadClusterNumXCC(module, sS, sgprInternalArgs1)
        module.add(divide(sJ, sL, sS, sR))

        # ---- XCC this cluster runs on, s, sJ = (s + c) // X, and P ----
        # s + c = (c // X)*X + s + c % X with s + c % X < 2X, and (s + c) % X = xcc.
        if persistentDP:
            sgprS = "ClusterAIDStart"
            module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sgprS), src1=sgpr(sR), comment="s + c % X"))
            module.add(SSubU32(dst=sgpr(sR), src0=sgpr(sP), src1=sgpr(sS)))
            module.add(SCmpGeU32(src0=sgpr(sP), src1=sgpr(sS), comment="s + c % X >= X?"))
            module.add(SCSelectB32(dst=sgpr(sP), src0=sgpr(sR), src1=sgpr(sP), comment="xcc = (s + c) % X"))
            module.add(SAddCU32(dst=sgpr(sJ), src0=sgpr(sJ), src1=0, comment="(s + c) // X"))
            module.add(SAddU32(dst=sgpr(sQ), src0=sgpr(sS), src1=1))
        else:
            sgprS = sT
            loadClusterXCC(module, sP)
            module.add(SCmpLtU32(src0=sgpr(sP), src1=sgpr(sR), comment="xcc < c % X?"))
            module.add(SCSelectB32(dst=sgpr(sS), src0=sgpr(sS), src1=0))
            module.add(SAddCU32(dst=sgpr(sJ), src0=sgpr(sJ), src1=0, comment="(s + c) // X"))
            module.add(SAddU32(dst=sgpr(sT), src0=sgpr(sS), src1=sgpr(sP)))
            module.add(SSubU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sR), comment="s = (xcc - c) % X"))
            # X is reloaded rather than held across s
            loadClusterNumXCC(module, sQ, sgprInternalArgs1)
            module.add(SAddU32(dst=sgpr(sQ), src0=sgpr(sQ), src1=1))
        module.add(SLShiftRightB32(dst=sgpr(sQ), shiftHex=hex(1), src=sgpr(sQ), comment="P = ceil(X / 2) XCCs on AID0"))

        # ---- l: AID0 takes [0, B), AID1 [B, Nc), each in dispatch order ----
        # c is folded in first so it is not held: G = aid ? c - f(s + c) : f(s + c), then
        #   l = G + f(s + Nc) on AID1 (= B + c - A),  G - f(s) on AID0 (= A).
        # aid = xcc >= P, i.e. min(xcc, P) == P.
        module.add(SMinU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sQ), comment="min(xcc, P)"))
        module.add(SMulI32(dst=sgpr(sJ), src0=sgpr(sJ), src1=sgpr(sQ)))
        module.add(SAddU32(dst=sgpr(sJ), src0=sgpr(sJ), src1=sgpr(sP), comment="f(s + c)"))
        module.add(SSubU32(dst=sgpr(sL), src0=sgpr(sL), src1=sgpr(sJ), comment="c - f(s + c)"))
        module.add(SCmpEQU32(src0=sgpr(sP), src1=sgpr(sQ), comment="on AID1?"))
        module.add(SCSelectB32(dst=sgpr(sJ), src0=sgpr(sL), src1=sgpr(sJ), comment="G"))
        module.add(SAddU32(dst=sgpr(sB), src0=sgpr(sgprS), src1=sgpr(sB), comment="s + Nc"))
        module.add(SMinU32(dst=sgpr(sT), src0=sgpr(sgprS), src1=sgpr(sQ), comment="f(s) = AID0 slots below s"))
        if not persistentDP:
            loadClusterNumXCC(module, sS, sgprInternalArgs1)
        module.add(divide(sB, sB, sS, sS))
        module.add(SMinU32(dst=sgpr(sS), src0=sgpr(sS), src1=sgpr(sQ)))
        module.add(SMulI32(dst=sgpr(sB), src0=sgpr(sB), src1=sgpr(sQ)))
        module.add(SAddU32(dst=sgpr(sB), src0=sgpr(sB), src1=sgpr(sS), comment="f(s + Nc)"))
        module.add(SSubU32(dst=sgpr(sS), src0=0, src1=sgpr(sT), comment="-f(s)"))
        module.add(SCmpEQU32(src0=sgpr(sP), src1=sgpr(sQ), comment="on AID1?"))
        module.add(SCSelectB32(dst=sgpr(sL), src0=sgpr(sB), src1=sgpr(sS)))
        module.add(SAddU32(dst=sgpr(sL), src0=sgpr(sL), src1=sgpr(sJ), comment="l = aid ? B + c - A : A"))
        module.add(SSubU32(dst=sgpr(sB), src0=sgpr(sB), src1=sgpr(sT), comment="B = AID0 clusters"))

        # ---- choose the split dim (split N along cy, split M along cx) ----
        module.add(labelSplitDim)
        loadClusterGrid()
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr("NumWorkGroups0"), src1=kernel["MacroTile0"], comment="M (A rows)"))
        module.add(SMulI32(dst=sgpr(sP), src0=sgpr("NumWorkGroups1"), src1=kernel["MacroTile1"], comment="N (B cols)"))
        module.add(SCmpLeU32(src0=sgpr(sT), src1=sgpr(sP), comment="duplicate the smaller operand"))
        module.add(SCBranchSCC0(labelName=labelSplitM.getLabelName()))

        def skipToBandIfWGM(label):
            # Branch to the band path only if H = |WGM| > 1; otherwise fall through to row-major.
            module.add(SAbsI32(dst=sgpr(sT), src=sgpr(sgprWGM), comment="H = |WGM|"))
            module.add(SCmpGtU32(src0=sgpr(sT), src1=1, comment="WGM bands inside the half?"))
            module.add(SCBranchSCC1(labelName=label.getLabelName()))

        def wgmBandedOrder():
            # in: sCx = F, sCy = S, sB = B, sL = l, sS = 0 (split N) / 1 (split M); out: sP = cx, sT = cy
            # Shared by split N and split M:
            #   1. find the rectangle of l: width W along the split dim, start line, and index j inside it
            #   2. pick the banded dim: sT = (WGM < 0) xor (split M)
            #        sT == 0: bands along the split dim (Lp = W, Lq = F)
            #        sT == 1: bands along the other dim (Lp = F, Lq = W)
            #   3. a full band holds H*Lq clusters: b = j // (H*Lq), r = j % (H*Lq)
            #   4. h = min(H, Lp - b*H); the last band may be shorter than H
            #   5. walk Lp first inside the band: p = b*H + r % h, q = r // h
            #   6. map (p, q) back to (split-dim coord, other coord) by sT; add the start line to the former
            #   7. map (split dim, other dim) to (cx, cy) by sS: cy is the split dim for split N, cx for split M
            # Branch-free: s_cselect does not touch SCC, so one compare can drive several selects.
            # Each value takes a register as soon as the previous one there is dead; the comments
            # name what a register holds from then on. H = |WGM| is recomputed at step 3.

            # ---- step 1: lines of F clusters along the split dim; line q0 = B // F holds l = B ----
            # With D = q0*F and E = ceil(B/F)*F:
            #   l <  D       lines [0, q0):     W = q0,       start line 0,    j = l
            #   D <= l < E   line q0:           W = 1,        start line q0,   j = l - D
            #   l >= E       lines [E/F, S):    W = S - E/F,  start line E/F,  j = l - E
            # D == E when B is a line boundary. Banding a rectangle one line wide keeps l in order.
            # The start line is picked first, so D and E are never held together: start*F is E
            # for l >= E and D otherwise, and the borrow of l - D tells l < D.
            module.add(divide(sB, sB, sCx, sP))
            module.add(SCmpLgU32(src0=sgpr(sP), src1=0, comment="B inside line q0?"))
            module.add(SCSelectB32(dst=sgpr(sP), src0=1, src1=0))
            module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sB), comment="E / F"))
            module.add(SSubU32(dst=sgpr(sCy), src0=sgpr(sCy), src1=sgpr(sP), comment="S - E/F"))
            module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sP), src1=sgpr(sCx), comment="E"))
            module.add(SCmpGeU32(src0=sgpr(sL), src1=sgpr(sT), comment="l >= E: lines [E/F, S)"))
            module.add(SCSelectB32(dst=sgpr(sCy), src0=sgpr(sCy), src1=1))
            module.add(SCSelectB32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sB), comment="E/F or q0"))
            module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sP), src1=sgpr(sCx), comment="E or D"))
            module.add(SSubU32(dst=sgpr(sT), src0=sgpr(sL), src1=sgpr(sT), comment="borrow: l < D, lines [0, q0)"))
            module.add(SCSelectB32(dst=sgpr(sCy), src0=sgpr(sB), src1=sgpr(sCy), comment="sCy = rectangle width W"))
            module.add(SCSelectB32(dst=sgpr(sB), src0=0, src1=sgpr(sP), comment="sB = rectangle start line"))
            module.add(SCSelectB32(dst=sgpr(sL), src0=sgpr(sL), src1=sgpr(sT), comment="sL = j, index inside the rectangle"))

            # ---- step 2: pick the banded dim: Lp / Lq ----
            module.add(SCmpGtI32(src0=sgpr(sgprWGM), src1=0, comment="WGM > 0: bands along cy"))
            module.add(SCSelectB32(dst=sgpr(sT), src0=0, src1=1))
            module.add(SXorB32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sS), comment="0: banded dim is the split dim"))
            module.add(SCmpEQU32(src0=sgpr(sT), src1=0))
            module.add(SCSelectB32(dst=sgpr(sP), src0=sgpr(sCy), src1=sgpr(sCx), comment="sP = Lp"))
            module.add(SCSelectB32(dst=sgpr(sCx), src0=sgpr(sCx), src1=sgpr(sCy), comment="sCx = Lq"))

            # ---- step 3: band b of j and index r inside the band ----
            module.add(SAbsI32(dst=sgpr(sCy), src=sgpr(sgprWGM), comment="sCy = H = |WGM|"))
            module.add(SMulI32(dst=sgpr(sCx), src0=sgpr(sCy), src1=sgpr(sCx), comment="H * Lq"))
            module.add(divide(sL, sL, sCx, sCx))
            module.add(SMulI32(dst=sgpr(sL), src0=sgpr(sL), src1=sgpr(sCy), comment="sL = b * H, sCx = r"))

            # ---- step 4: actual height h of this band ----
            module.add(SSubU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sL)))
            module.add(SMinU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sCy), comment="sP = h = min(H, Lp - b*H)"))

            # ---- step 5: inside the band walk Lp (height h) first, then Lq ----
            module.add(divide(sCx, sCx, sP, sP))
            module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sL), comment="sP = p = b*H + r % h, sCx = q"))

            # ---- step 6: (p, q) to (split-dim coord, other coord) ----
            module.add(SCmpEQU32(src0=sgpr(sT), src1=0))
            module.add(SCSelectB32(dst=sgpr(sCy), src0=sgpr(sP), src1=sgpr(sCx), comment="split-dim coord in half"))
            module.add(SCSelectB32(dst=sgpr(sL), src0=sgpr(sCx), src1=sgpr(sP), comment="other coord"))
            module.add(SAddU32(dst=sgpr(sCy), src0=sgpr(sCy), src1=sgpr(sB), comment="+ rectangle start line"))

            # ---- step 7: (split dim, other dim) to (cx, cy) ----
            module.add(SCmpEQU32(src0=sgpr(sS), src1=0, comment="split N?"))
            module.add(SCSelectB32(dst=sgpr(sT), src0=sgpr(sCy), src1=sgpr(sL), comment="cy"))
            module.add(SCSelectB32(dst=sgpr(sP), src0=sgpr(sL), src1=sgpr(sCy), comment="cx"))

        # split N halves along cy with F = Cx; split M halves along cx with F = Cy.
        # Both leave sP = new cx, sT = new cy for labelApply. Each branch checks the runtime WGM
        # first: band order goes to BandN / BandM, otherwise row-major.
        module.add(labelSplitN)
        skipToBandIfWGM(labelBandN)
        module.add(divide(sT, sL, sCx, sP))
        module.add(SBranch(labelName=labelApply.getLabelName()))
        module.add(labelSplitM)
        skipToBandIfWGM(labelBandM)
        module.add(divide(sP, sL, sCy, sT))
        module.add(SBranch(labelName=labelApply.getLabelName()))

        # wgmBandedOrder inputs: sCx = F (undivided dim), sCy = S (length of the split dim),
        # sS = split direction.
        module.add(labelBandN)
        module.add(SMovB32(dst=sgpr(sS), src=0, comment="split N"))
        module.add(SBranch(labelName=labelBand.getLabelName()))
        module.add(labelBandM)
        module.add(SMovB32(dst=sgpr(sT), src=sgpr(sCx)))
        module.add(SMovB32(dst=sgpr(sCx), src=sgpr(sCy), comment="F = Cy"))
        module.add(SMovB32(dst=sgpr(sCy), src=sgpr(sT), comment="S = Cx"))
        module.add(SMovB32(dst=sgpr(sS), src=1, comment="split M"))
        module.add(labelBand)
        wgmBandedOrder()
        writer.vgprPool.checkIn(tmpVgpr)

        module.add(labelApply)
        # ---- new (cx, cy) back to WorkGroup0/1, peer position unchanged ----
        module.add(SLShiftLeftB32(dst=sgpr(sP), shiftHex=hex(log2cs), src=sgpr(sP), comment="new cx * Cs"))
        module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sP), comment="WorkGroup0 = new cx * Cs + peer x"))
        module.add(SLShiftLeftB32(dst=sgpr(sT), shiftHex=hex(log2ck), src=sgpr(sT), comment="new cy * Ck"))
        module.add(SAddU32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=sgpr(sT), comment="WorkGroup1 = new cy * Ck + peer y"))

        if not persistentDP:
            # ---- padded work-groups exit at their remapped position (GSU == 1 here) ----
            labelPadNoExit = Label(writer.labels.getNameInc("ClusterAIDRemapPadNoExit"), "")
            module.add(SCmpLtU32(src0=sgpr("WorkGroup0"), src1=sgpr("NumWorkGroups0"), comment="WorkGroup0 < tilesM?"))
            module.add(SCSelectB32(dst=sgpr(sT), src0=sgpr("NumWorkGroups1"), src1=0))
            module.add(SCmpLtU32(src0=sgpr("WorkGroup1"), src1=sgpr(sT), comment="and WorkGroup1 < tilesN?"))
            module.add(SCBranchSCC1(labelName=labelPadNoExit.getLabelName()))
            module.add(SEndpgm(comment="padded work-group: exit before any load/barrier"))
            module.add(labelPadNoExit)

    if persistentDP:
        module.add(labelEnd)
        # Padded peers of the (remapped) block stay in the loop as phantom tiles.
        from .ClusterTileMapping import ClusterTileMapping
        module.add(ClusterTileMapping.clampPhantomTile(writer, kernel))
        return module
    module.add(clusterRemapMulticastMasks(writer, kernel))
    module.add(labelEnd)
    return module

def clusterRemapMulticastMasks(writer, kernel):
    """Recompute the multicast masks for the remapped cluster position."""
    from .ClusterLoad import ClusterLoadTDM
    module = Module("ClusterRemapMulticastMasks")
    clusterComp = ClusterLoadTDM.find(writer)
    if not (kernel["Multicast"] and clusterComp):
        return module
    cs, ck = kernel["ClusterDim"]
    module.addComment1("multicast masks of the remapped cluster position")
    # computeMasks: sTmp+0 / sTmp+4 are scratch, sTmp+1..3 = wg_x, wg_y, nwg_x
    with writer.allocTmpSgpr(5, alignment=1, tag="ClusterRemapMulticastMasks") as tmp:
        sTmp = tmp.idx
        module.add(SAndB32(dst=sgpr(sTmp + 1), src0=sgpr("WorkGroup0"), src1=hex(cs - 1), comment="wg_x"))
        module.add(SAndB32(dst=sgpr(sTmp + 2), src0=sgpr("WorkGroup1"), src1=hex(ck - 1), comment="wg_y"))
        module.add(SMovB32(dst=sgpr(sTmp + 3), src=cs, comment="nwg_x"))
        module.add(clusterComp.computeMasks(writer, kernel, sgprWgX=sTmp + 1, sgprWgY=sTmp + 2,
                                            sgprNWgX=sTmp + 3, sTmp=sTmp))
    return module

def chiplet_transform_chunked(writer, kernel, sgprNumXCC, sgprIndex, sgprNumWG, sgprChunkSize):
    module = Module()

    sgprTmp  = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprTmp", preventOverflow=False)
    sgprTmp2 = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprTmp2", preventOverflow=False)

    sgprLocalId = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprLocalId", preventOverflow=False)
    sgprChunkId = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprChunkId", preventOverflow=False)
    sgprPosInChunk = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprPosInChunk", preventOverflow=False)
    sgprXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprXCC", preventOverflow=False)

    tmpVgpr = writer.vgprPool.checkOutAligned(6,2, tag="chiplet_transform_chunked_tmpVgpr")
    tmpVgprRes = ContinuousRegister(tmpVgpr, 6)

    labelEnd = Label(writer.labels.getUniqueNamePrefix("ChipletTransformChunkEnd"), comment="")
    module.addComment0("Chiplet Transform Chunked")

    # Compute sgprTmp = numWG, sgprTmp2 = numXCC * chunk_size
    module.add(SMulI32(dst=sgpr(sgprTmp2), src0=sgpr(sgprNumXCC), src1=sgpr(sgprChunkSize), comment="Compute total number of tiles"))
    # compute (numWG // (numXCC * chunkSize)) and localId = index // numXCC, note: sgprPosInChunk is not used
    module.add(scalarUInt24DivideAndRemainderPair(qReg=[sgprLocalId,sgprTmp], dReg=[sgprIndex,sgprNumWG], \
                                                  divReg=[sgprNumXCC,sgprTmp2], rReg=[sgprXCC, sgprPosInChunk], tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
    # (numWG // (numXCC * chunkSize)) * (numXCC * chunkSize)
    module.add(SMulI32(dst=sgpr(sgprTmp), src0=sgpr(sgprTmp), src1=sgpr(sgprTmp2), comment=""))
    # check,     if index > (num_workgroups // (num_xcds * chunk_size)) * (num_xcds * chunk_size)
    module.add(SCmpGtU32(src0=sgpr(sgprIndex), src1=sgpr(sgprTmp), comment=""))
    module.add(SCBranchSCC1(labelEnd.getLabelName()))

    # Calculate: index = chunk_idx * num_xcds * chunk_size + xcd * chunk_size + pos_in_chunk
    # chunk ID, pos_in_chunk
    module.add(scalarUInt24DivideAndRemainder(qReg=sgprChunkId, dReg=sgprLocalId, divReg=sgprChunkSize, rReg=sgprPosInChunk, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
    # xcc * chunk_size
    module.add(SMulI32(dst=sgpr(sgprTmp), src0=sgpr(sgprXCC), src1=sgpr(sgprChunkSize), comment=""))
    # chunkId * numxcc * chunk_size
    module.add(SMulI32(dst=sgpr(sgprTmp2), src0=sgpr(sgprChunkId), src1=sgpr(sgprTmp2), comment=""))
    module.add(SAddU32(dst=sgpr(sgprTmp), src0=sgpr(sgprTmp), src1=sgpr(sgprPosInChunk), comment=""))
    module.add(SAddU32(dst=sgpr(sgprIndex), src0=sgpr(sgprTmp), src1=sgpr(sgprTmp2), comment=""))

    module.add(labelEnd)

    writer.sgprPool.checkIn(sgprXCC)
    writer.sgprPool.checkIn(sgprPosInChunk)
    writer.sgprPool.checkIn(sgprChunkId)
    writer.sgprPool.checkIn(sgprLocalId)
    writer.sgprPool.checkIn(sgprTmp)
    writer.sgprPool.checkIn(sgprTmp2)
    writer.vgprPool.checkIn(tmpVgpr)

    return module

# Remap 1D workgroup ID
def chiplet_transform(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN):

    numXCC = 8
    module = Module()

    sgprXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprXCC")
    sgprPOSINXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprPOSINXCC")
    sgprNumXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprNumXCC")

    sgprMinPerXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprMinPerXCC")
    sgprExtraWG = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprExtraWG")
    sgprTmp = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprTmp")

    tmpVgpr = writer.vgprPool.checkOutAligned(6,2, tag="chiplet_transform_tmpVgpr")
    tmpVgprRes = ContinuousRegister(tmpVgpr, 6)

    module.add(SMovB32(dst=sgpr(sgprNumXCC), src=numXCC, comment=""))
    module.add(SMulI32(dst=sgpr(sgprTmp), src0=sgpr(sgprNumTilesM), src1=sgpr(sgprNumTilesN), comment="Compute total number of tiles"))

    # POSINXCC = Index // NumXCC
    # - ID in XCC
    # XCC = Index % NumXCC
    # - XCC ID
    #
    # MinPerXCC = TotalNumTiles // NumXCC
    # ExtraWG = TotalNumTiles % NumXCC
    module.add(scalarUInt24DivideAndRemainderPair(qReg=[sgprPOSINXCC,sgprMinPerXCC], dReg=[sgprIndex,sgprTmp], \
                                                  divReg=[sgprNumXCC,sgprNumXCC], rReg=[sgprXCC,sgprExtraWG], tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"]))

    module.add(SMulI32(dst=sgpr(sgprIndex), src0=sgpr(sgprXCC), src1=sgpr(sgprMinPerXCC), comment=""))
    module.add(SCmpLtU32(sgpr(sgprXCC), sgpr(sgprExtraWG), comment=""))
    module.add(SCSelectB32(dst=sgpr(sgprTmp), src0=sgpr(sgprXCC), src1=sgpr(sgprExtraWG)))
    module.add(SAddU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprTmp), comment=""))
    module.add(SAddU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprPOSINXCC), comment=""))

    writer.sgprPool.checkIn(sgprXCC)
    writer.sgprPool.checkIn(sgprPOSINXCC)
    writer.sgprPool.checkIn(sgprNumXCC)
    writer.sgprPool.checkIn(sgprMinPerXCC)
    writer.sgprPool.checkIn(sgprExtraWG)
    writer.sgprPool.checkIn(sgprTmp)
    writer.vgprPool.checkIn(tmpVgpr)

    return module

###################################################################################################
###################################################################################################
# SpaceFillingCurveWalk:
# Main entry point for space-fill walk
#
# Inputs: sgprWGM, sgprIndex
# sgprWGM: Stores num tiles in M/N directions for each level.
#   Format: (msb) [GridDimN_L2, GridDimM_L2, GridDimN_L1, GridDimM_L1] (lsb)
#       GridDim{M,N}_L{1,2} - Number of tiles in the M,N dims for each level. 8bit values each.
# sgprIndex: 1D global index [0, numTotalTiles]
#
# Conventions:
#      M,Y are used to reference rows of C matrix.
#      N,X are used to reference cols of C matrix.
#
###################################################################################################
###################################################################################################
def SpaceFillingCurveWalk(writer, kernel, sgprWGM):
    module = Module("remapSpaceFillingCurveWalk")

    # Currently disable check, since we ensure correct values are passed host-side
    checkWGMForZeroes = False
    if checkWGMForZeroes:
        # if gridDim is zero in wgm, set to 1.
        ts = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_ts")
        for i in range(4):
            module.add(SAndB32(dst=sgpr(ts), src0=sgpr(sgprWGM), src1=hex(0x000000ff << (i * 8)), comment=""))
            module.add(SCmpEQU32(src0=sgpr(ts), src1=0, comment=""))
            module.add(SCSelectB32(dst=sgpr(ts), src0=hex(0x00000001 << (i * 8)), src1=sgpr(ts)))
            module.add(SOrB32(dst=sgpr(sgprWGM), src0=sgpr(sgprWGM), src1=sgpr(ts)))
        writer.sgprPool.checkIn(ts)

    # For non-streamK kernels we need to recompute the 1D global tile index
    # For StreamK we store the global tile index when its computed in tileIndexToWorkGroup(...) in StreamK.py
    sgprIndex = "WorkGroup0"
    if not isPersistent(kernel):
        sgprTmp = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_sgprTmp")
        # Recompute the 1D ID from 2D IDs
        module.add(SMulI32(dst=sgpr(sgprTmp), src0=sgpr("WorkGroup1"), src1=sgpr("NumWorkGroups0"), comment=""))
        module.add(SAddU32(dst=sgpr(sgprIndex), src0=sgpr("WorkGroup0"), src1=sgpr(sgprTmp), comment=""))
        writer.sgprPool.checkIn(sgprTmp)
    else:
        module.add(SMovB32(dst=sgpr(sgprIndex), src=sgpr("PersistentTileID"), comment=""))

    # Global number of WGs in M, N directions.
    # sgprNumTiles{M,N} may be overwritten so we store NumWorkGroups{0,1} values in them.
    sgprNumTilesM = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_sgprNumTilesM")
    sgprNumTilesN = writer.sgprPool.checkOut(1, tag="spaceFillingCurveWalk_sgprNumTilesN")
    module.add(SMovB32(dst=sgpr(sgprNumTilesM), src=sgpr("NumWorkGroups0")))
    module.add(SMovB32(dst=sgpr(sgprNumTilesN), src=sgpr("NumWorkGroups1")))

    # Store sgprs in sgprsToStore to a single vgpr. This allows them to be
    # reused as tmps sgprs. The values are restored at the end of this subroutine (SpaceFillingCurveWalk)
    # If sgprsToStore is set to empty array, no sgprs are stored in a vgpr.
    sgprsToStore = ["NumWorkGroups0", "NumWorkGroups1", "Alpha", "Beta",\
                    "WorkGroup2", "StreamKLocalStart", "PersistentIterationEnd", \
                    "LoopCounterL", "OrigLoopCounterL", "SizesSum"]
    if len(sgprsToStore):
        vgprSgprPool = writer.vgprPool.checkOut(1, tag="SpaceFillingCurveWalk_vgprSgprPool")
    for sgprVarsId in range(len(sgprsToStore)):
        sgprVars = sgprsToStore[sgprVarsId]
        if sgprVars not in writer.sgprs:
            continue
        module.add(VWritelaneB32(dst=vgpr(vgprSgprPool), src0=sgpr(sgprVars), src1=sgprVarsId, comment="Storing %s to vgpr"%sgprVars))
        writer.addSgprVarToPool(sgprVars)

    # Apply XCC remap
    # Apply a permtutation of all sgprIndex values. This will overwrite sgprIndex.
    useXCCRemap = len(kernel["SpaceFillingAlgo"])
    if useXCCRemap:
      module.add(chiplet_transform(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN))


    # Starting (M,N) tile offset
    sgprGlobal       = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillingCurveWalk_sgprGlobal")
    sgprGlobalY      = sgprGlobal
    sgprGlobalX      = sgprGlobal+1

    # Init X,Y tile offets to zero, these will be iteratively updated at each level to
    # point to a specific tile of C
    module.add(SMovB64(dst=sgpr(sgprGlobal,2), src=0))

    numLevels = writer.states.WGMTransformLevels
    if numLevels > 1:

    ##############################################################################################
    #
    # Partition C with MxN tiles to 4 blocks as follows
    #
    # | B0 | B3 |
    # | B1 | B2 |
    #
    #  Set M = M1 + M2, N = N1 + N2
    #
    #  B0 - Subpartition with M1xN1 tiles
    #    - The multi-level walks are applied to this block
    #
    #  Single level walks are applied to the remaining blocks, these contain the edge tiles
    #  B1 - Subpartition with M2xN1 tiles
    #  B2 - Subpartition with M2xN2 tiles
    #  B3 - Subpartition with M1xN2 tiles
    #
    #  M1 = RoundDown(GlobalGridM, GridM_L1 * GridM_L2), M1 is a multiple of GridM_L1 * GridM_L2
    #  N1 = RoundDown(GlobalGridN, GridN_L1 * GridN_L2), N1 is a multiple of GridN_L1 * GridN_L2
    #
    ##############################################################################################

        # Allocate as 64b aligned to use b64 SALUs when possible
        sgprNumTilesMN1 = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillingCurveWalk_sgprNumTilesMN1")
        sgprNumTilesMN2 = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillingCurveWalk_sgprNumTilesMN2")
        sgprNumTilesM1 = sgprNumTilesMN1
        sgprNumTilesN1 = sgprNumTilesMN1+1
        sgprNumTilesM2 = sgprNumTilesMN2
        sgprNumTilesN2 = sgprNumTilesMN2+1

        sgprTemp = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_sgprTemp")
        sgprTemp2 = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_sgprTemp2")

        tmpVgpr = writer.vgprPool.checkOutAligned(6,2, tag="SpaceFillingCurveWalk_tmpVgpr")
        tmpVgprRes = ContinuousRegister(tmpVgpr, 6)
        # Fetch GridM_L1, GridM_L2 and calculate GridM_L1 * GridM_L2
        module.add(SAndB32(dst=sgpr(sgprNumTilesM1), src0=sgpr(sgprWGM), src1="0x000000ff"))
        if numLevels == 3:
            module.add(SAndB32(dst=sgpr(sgprTemp), src0=sgpr(sgprWGM), src1="0x00ff0000"))
            module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=16, comment=""))
            module.add(SMulI32(dst=sgpr(sgprNumTilesM1), src0=sgpr(sgprTemp), src1=sgpr(sgprNumTilesM1)))
        # Fetch GridN_L1, GridN_L2 and calculate GridN_L1 * GridN_L2
        module.add(SAndB32(dst=sgpr(sgprNumTilesN1), src0=sgpr(sgprWGM), src1="0x0000ff00"))
        module.add(SLShiftRightB32(dst=sgpr(sgprNumTilesN1), src=sgpr(sgprNumTilesN1), shiftHex=8, comment=""))
        if numLevels == 3:
            module.add(SAndB32(dst=sgpr(sgprTemp), src0=sgpr(sgprWGM), src1="0xff000000"))
            module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=24, comment=""))
            module.add(SMulI32(dst=sgpr(sgprNumTilesN1), src0=sgpr(sgprTemp), src1=sgpr(sgprNumTilesN1)))

        # Calculate M2,N2
        module.add(scalarUInt24DivideAndRemainderPair(qReg=[], dReg=[sgprNumTilesM,sgprNumTilesN], \
                                                      divReg=[sgprNumTilesM1,sgprNumTilesN1], rReg=[sgprNumTilesM2,sgprNumTilesN2], \
                                                      tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, doQuotient=False))
        writer.vgprPool.checkIn(tmpVgpr)

        labelTransformN = Label(writer.labels.getUniqueNamePrefix("TransformNLevels"), comment="")
        labelTransform1 = Label(writer.labels.getUniqueNamePrefix("Transform1Level"), comment="")
        labelTransformsEnd = Label(writer.labels.getUniqueNamePrefix("TransformsEnd"), comment="")

        # Check if sgprIndex points to a tile in Block0 (M1xN1)
        module.add(SSubU32(dst=sgpr(sgprNumTilesN1), src0=sgpr(sgprNumTilesN), src1=sgpr(sgprNumTilesN2), comment=""))
        module.add(SSubU32(dst=sgpr(sgprNumTilesM1), src0=sgpr(sgprNumTilesM), src1=sgpr(sgprNumTilesM2), comment=""))
        module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprNumTilesN1), src1=sgpr(sgprNumTilesM1)))
        module.add(SCmpLtU32(sgpr(sgprIndex), sgpr(sgprTemp), comment=""))
        module.add(SCBranchSCC1(labelName=labelTransformN.getLabelName(), comment=""))


        # Check if sgprIndex points to a tile in Block1 (M2xN1)
        # Global offsets start at tile (M1, 0)
        module.add(SSubU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprTemp), comment=""))
        module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprNumTilesM2), src1=sgpr(sgprNumTilesN1)))
        module.add(SCmpLtU32(sgpr(sgprIndex), sgpr(sgprTemp), comment=""))
        module.add(SCSelectB32(dst=sgpr(sgprGlobalY), src0=sgpr(sgprNumTilesM1), src1=sgpr(sgprGlobalY)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesM), src0=sgpr(sgprNumTilesM2), src1=sgpr(sgprNumTilesM)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesN), src0=sgpr(sgprNumTilesN1), src1=sgpr(sgprNumTilesN)))
        module.add(SCBranchSCC1(labelName=labelTransform1.getLabelName(), comment=""))

        # Check if sgprIndex points to a tile in Block2 (M2xN2)
        # Global offsets start at tile (M1, N1)
        module.add(SSubU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprTemp), comment=""))
        module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprNumTilesM2), src1=sgpr(sgprNumTilesN2)))
        module.add(SCmpLtU32(sgpr(sgprIndex), sgpr(sgprTemp), comment=""))
        module.add(SCSelectB64(dst=sgpr(sgprGlobalY,2), src0=sgpr(sgprNumTilesM1,2), src1=sgpr(sgprGlobalY,2)))
        module.add(SCSelectB64(dst=sgpr(sgprNumTilesM,2), src0=sgpr(sgprNumTilesM2,2), src1=sgpr(sgprNumTilesM,2)))
        module.add(SCBranchSCC1(labelName=labelTransform1.getLabelName(), comment=""))

        # Check if sgprIndex points to a tile in Block3 (M1xN2)
        # Global offsets start at tile (0, N1)
        module.add(SSubU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprTemp), comment=""))
        module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprNumTilesM1), src1=sgpr(sgprNumTilesN2)))
        module.add(SCmpLtU32(sgpr(sgprIndex), sgpr(sgprTemp), comment=""))
        module.add(SCSelectB32(dst=sgpr(sgprGlobalX), src0=sgpr(sgprNumTilesN1), src1=sgpr(sgprGlobalX)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesM), src0=sgpr(sgprNumTilesM1), src1=sgpr(sgprNumTilesM)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesN), src0=sgpr(sgprNumTilesN2), src1=sgpr(sgprNumTilesN)))
        module.add(SCBranchSCC1(labelName=labelTransform1.getLabelName(), comment=""))

        # Start of multi-level walk code-path
        module.add(labelTransformN)
        module.add(TransformNLevels(writer, kernel, sgprIndex, sgprNumTilesM1, sgprNumTilesN1, sgprWGM, sgprGlobalY, sgprGlobalX, numLevels))
        module.add(SBranch(labelName=labelTransformsEnd.getLabelName()))

        # Start of single-level walk code-path, to handle edge tiles
        module.add(labelTransform1)
        module.add(TransformNLevels(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN, sgprWGM, sgprGlobalY, sgprGlobalX, 1))

        module.add(labelTransformsEnd)

        writer.sgprPool.checkIn(sgprNumTilesMN1)
        writer.sgprPool.checkIn(sgprNumTilesMN2)
        writer.sgprPool.checkIn(sgprTemp)
        writer.sgprPool.checkIn(sgprTemp2)

    else:
        module.add(TransformNLevels(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN, sgprWGM, sgprGlobalY, sgprGlobalX, 1))

    writer.sgprPool.checkIn(sgprGlobal)
    writer.sgprPool.checkIn(sgprNumTilesM)
    writer.sgprPool.checkIn(sgprNumTilesN)

    # Restore sgprs listed in sgprsToStore to their original sgprs
    for sgprVarsId in range(len(sgprsToStore)):
        sgprVars = sgprsToStore[sgprVarsId]
        if sgprVars not in writer.sgprs:
            continue
        module.add(VReadlaneB32(dst=sgpr(sgprVars), src0=vgpr(vgprSgprPool), src1=sgprVarsId, comment="Restoring %s to sgpr"%sgprVars))
        writer.removeSgprVarFromPool(sgprVars)

    if len(sgprsToStore):
        module.add(SNop(waitState=1, comment=""))
        writer.vgprPool.checkIn(vgprSgprPool)

    return module

###################################################################################################
# TransformNLevels:
# Main driver of nested orderings, only supports 1,2,3 Levels. This applies ordering to a subpartition
# of C matrix
#
# Inputs:
#   - sgprIndex: 1D tile index for subpartition ranges [0, numTilesM * numTilesN - 1]
#   - sgprNumTiles{M,N}: Number of C-matrix tiles in subpartition in {M,N} dim
#   - sgprWGM: Stores num tiles in M/N directions for each level.
#      Format: (msb) [GridDimN_L2, GridDimM_L2, GridDimN_L1, GridDimM_L1] (lsb)
#   - sgprGlobal{Y,X}: Stores global tile offset. Initial offsets are set to upper left corner of
#        the subpartition. This will be updated with local index computations in this subroutine
#
# Level-1
#   - First level has local grid size of (GridDimM_L1 x GridDimN_L1)
# Level-2
#   - Second level has local grid size of (GridDimM_L2 x GridDimN_L2)
# Level-3
#   - Third level has local grid size of GM x GN where
#      G{M,N} = floor(NumTiles{M,N} // (GridDim{M,N}_L1 * GridDim{M,N}_L2)) * (GridDim{M,N}_L1 * GridDim{M,N}_L2)
#      The grid sizes at this level is not explicitly specified, it is computed using grid sizes from previous
#      levels and the global number of M/N tiles in the subpartition
###################################################################################################
def TransformNLevels(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN, sgprWGM, sgprGlobalY, sgprGlobalX, numLevels):

    module = Module()
    numLevels = min(numLevels, writer.states.WGMTransformLevels)

    sgprCumulativeDenominator = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprCumulativeDenominator")

    if numLevels > 1:
        sgprCumulativeX = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprCumulativeX")
        sgprCumulativeY = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprCumulativeY")
        sgprBlockM       = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprBlockM")
        sgprBlockN       = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprBlockN")

    sgprLocalXY      = writer.sgprPool.checkOutAligned(2,2, tag="TransformNLevels_sgprLocalXY")
    sgprLocalY       = sgprLocalXY
    sgprLocalX       = sgprLocalXY + 1
    sgprTemp         = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprTemp")

    SFCO = kernel["SpaceFillingAlgo"]

    # Default cumulative values
    module.add(SMovB32(dst=sgpr(sgprCumulativeDenominator), src=1))
    if numLevels > 1:
        module.add(SMovB32(dst=sgpr(sgprCumulativeX), src=1))
        module.add(SMovB32(dst=sgpr(sgprCumulativeY), src=1))
        module.add(SMovB32(dst=sgpr(sgprTemp), src=sgpr(sgprWGM)))

    if numLevels > 1:
        # Multi-level code-path
        for lvl in range(numLevels):
            module.addComment0("Transform Level-%u"%lvl)

            if lvl != numLevels - 1:
                # Read grid dims for WGM if not last level
                module.add(SAndB32(dst=sgpr(sgprBlockM), src0=sgpr(sgprTemp), src1="0x000000ff"))
                module.add(SAndB32(dst=sgpr(sgprBlockN), src0=sgpr(sgprTemp), src1="0x0000ff00"))
                module.add(SLShiftRightB32(dst=sgpr(sgprBlockN), src=sgpr(sgprBlockN), shiftHex=8, comment=""))
            else:
                # Compute grid dims from current level using dims from previous levels
                tmpVgpr = writer.vgprPool.checkOutAligned(6,2, tag="TransformNLevels_tmpVgpr")
                tmpVgprRes = ContinuousRegister(tmpVgpr, 6)
                # Fetch numTilesM for the particular level
                module.add(SAndB32(dst=sgpr(sgprBlockM), src0=sgpr(sgprWGM), src1="0x000000ff"))
                if numLevels == 3:
                    module.add(SAndB32(dst=sgpr(sgprTemp), src0=sgpr(sgprWGM), src1="0x00ff0000"))
                    module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=16, comment=""))
                    module.add(SMulI32(dst=sgpr(sgprBlockM), src0=sgpr(sgprTemp), src1=sgpr(sgprBlockM)))
                # Fetch numTilesN for the particular level
                module.add(SAndB32(dst=sgpr(sgprBlockN), src0=sgpr(sgprWGM), src1="0x0000ff00"))
                module.add(SLShiftRightB32(dst=sgpr(sgprBlockN), src=sgpr(sgprBlockN), shiftHex=8, comment=""))
                if numLevels == 3:
                    module.add(SAndB32(dst=sgpr(sgprTemp), src0=sgpr(sgprWGM), src1="0xff000000"))
                    module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=24, comment=""))
                    module.add(SMulI32(dst=sgpr(sgprBlockN), src0=sgpr(sgprTemp), src1=sgpr(sgprBlockN)))

                module.add(scalarUInt24DivideAndRemainderPair(qReg=[sgprBlockM,sgprBlockN], dReg=[sgprNumTilesM,sgprNumTilesN], \
                                                              divReg=[sgprBlockM,sgprBlockN], rReg=[-1,-1], tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
                writer.vgprPool.checkIn(tmpVgpr)

            ##############################################
            # Generate ordering requested. This is build-time generated. No runtime dispatch
            if SFCO[lvl] == 0: # ColMajorOrder
                module.add(ColRowMajor(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, True))
            elif SFCO[lvl] == 1: # RowMajorOrder
                module.add(ColRowMajor(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, False))
            elif SFCO[lvl] in range(2,6): # HilbertOrderSimple
                orderID = SFCO[lvl]
                module.add(SpaceFillCurveSimpleImpl(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, orderID))

            # Update global indices with contributions from local indices
            module.add(SMulI32(dst=sgpr(sgprLocalX), src0=sgpr(sgprLocalX), src1=sgpr(sgprCumulativeX)))
            module.add(SMulI32(dst=sgpr(sgprLocalY), src0=sgpr(sgprLocalY), src1=sgpr(sgprCumulativeY)))
            module.addComment0("Updating global offsets with local offsets")
            module.add(SAddU32(dst=sgpr(sgprGlobalX), src0=sgpr(sgprLocalX), src1=sgpr(sgprGlobalX)))
            module.add(SAddU32(dst=sgpr(sgprGlobalY), src0=sgpr(sgprLocalY), src1=sgpr(sgprGlobalY)))

            if lvl != numLevels - 1:
                module.add(SMulI32(dst=sgpr(sgprCumulativeX), src0=sgpr(sgprBlockN), src1=sgpr(sgprCumulativeX)))
                module.add(SMulI32(dst=sgpr(sgprCumulativeY), src0=sgpr(sgprBlockM), src1=sgpr(sgprCumulativeY)))
                module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=16, comment=""))
    else:
        # Single-level code-path
        lvl = 0
        sgprBlockM = sgprNumTilesM
        sgprBlockN = sgprNumTilesN
        if SFCO[lvl] == 0: # ColMajorOrder
            module.add(ColRowMajor(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, True))
        elif SFCO[lvl] == 1: # RowMajorOrder
            module.add(ColRowMajor(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, False))
        elif SFCO[lvl] in range(2,6): # HilbertOrderSimple
            orderID = SFCO[0]
            module.add(SpaceFillCurveSimpleImpl(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, orderID))
        module.addComment0("Updating global offsets with local offsets")
        module.add(SAddU32(dst=sgpr(sgprGlobalX), src0=sgpr(sgprLocalX), src1=sgpr(sgprGlobalX)))
        module.add(SAddU32(dst=sgpr(sgprGlobalY), src0=sgpr(sgprLocalY), src1=sgpr(sgprGlobalY)))

    # Global offset computation done. Store values
    module.addComment0("Done with tile transforms. Storing globalY/X offsets to WG Ids")
    module.add(SMovB32(dst=sgpr("WorkGroup0"), src=sgpr(sgprGlobalY), comment="Store globalOffsetY"))
    module.add(SMovB32(dst=sgpr("WorkGroup1"), src=sgpr(sgprGlobalX), comment="Store globalOffsetX"))

    writer.sgprPool.checkIn(sgprCumulativeDenominator)
    if numLevels > 1:
        writer.sgprPool.checkIn(sgprCumulativeX)
        writer.sgprPool.checkIn(sgprCumulativeY)
        writer.sgprPool.checkIn(sgprBlockM)
        writer.sgprPool.checkIn(sgprBlockN)
    writer.sgprPool.checkIn(sgprLocalXY)
    writer.sgprPool.checkIn(sgprTemp)

    return module

###############################################################################
###############################################################################
#
# Implementations of various orderings
#
###############################################################################
###############################################################################


###################################################################################################
# OrderingPreamble:
# Shared logic common across all ordering impls which computes local indices and tile offsets
# given grid sizes and cumulative denominator and current level
#
###################################################################################################
def OrderingPreamble(writer, kernel, sgprIndex, sgprGridY, sgprGridX, sgprCumulativeDenominator, sgprLocalIndex, lvl):
    module = Module()

    sgprTemp = writer.sgprPool.checkOut(1, tag="OrderingPreamble_sgprTemp")
    tmpVgpr = writer.vgprPool.checkOutAligned(4,2, tag="OrderingPreamble_tmpVgpr")
    tmpVgprRes = ContinuousRegister(tmpVgpr, 4)
    module.addComment0("Computing local indices for level-%u"%lvl)
    # index // cumulativeDenom
    if lvl == 0:
        # For lowest level, cumulativeDenom will always be 1, so skip the division
        module.add(SMovB32(dst=sgpr(sgprLocalIndex), src=sgpr(sgprIndex)))
    else:
        # For higher levels, we compute "global index" for this level. sgprIndex = sgprIndex // sgprCumulativeDenominator
        module.add(scalarUInt24DivideAndRemainder(qReg=sgprLocalIndex, dReg=sgprIndex, divReg=sgprCumulativeDenominator, rReg=-1, \
                                                  tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))

    module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprGridX), src1=sgpr(sgprGridY)))
    # Computes final local index from "global index" of this level,
    # sgprLocalIndex = (sgprIndex // sgprCumulativeDenominator) % (gridX * gridY), qReg not used
    module.add(scalarUInt24DivideAndRemainder(qReg=-1, dReg=sgprLocalIndex, divReg=sgprTemp, rReg=sgprLocalIndex, \
                                              tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, doQuotient=False))

    module.add(SMulI32(dst=sgpr(sgprCumulativeDenominator), src0=sgpr(sgprCumulativeDenominator), src1=sgpr(sgprTemp)))
    module.addComment0("Done computing local indices for level-%u. Index store in s%u"%(lvl, sgprLocalIndex))

    writer.sgprPool.checkIn(sgprTemp)
    writer.vgprPool.checkIn(tmpVgpr)

    return module


###################################################################################################
# ColRowMajor:
# Computes column or row major ordering for a subparition of C
#
###################################################################################################
def ColRowMajor(writer, kernel, sgprIndex, sgprGridY, sgprGridX, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, isCol):
    module = Module("RowMajor")

    sgprLocalIndex   = writer.sgprPool.checkOut(1, tag="ColRowMajor_sgprLocalIndex")

    module.addComment0("Start of Col/Row Major ordering transform")
    # Calculate local index for this order, and update cumulativedenom
    module.add(OrderingPreamble(writer, kernel, sgprIndex, sgprGridY, sgprGridX, sgprCumulativeDenominator, sgprLocalIndex, lvl))

    # Temp vpgr for div, rem calcs
    tmpVgpr = writer.vgprPool.checkOutAligned(4,2, tag="ColRowMajor_tmpVgpr")
    tmpVgprRes = ContinuousRegister(tmpVgpr, 4)

    qReg   = sgprLocalX if isCol else sgprLocalY
    divReg = sgprGridY  if isCol else sgprGridX
    rReg   = sgprLocalY if isCol else sgprLocalX

    module.add(scalarUInt24DivideAndRemainder(qReg=sgprLocalX, dReg=sgprLocalIndex, divReg=sgprGridY, rReg=sgprLocalY, \
                                              tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))

    module.addComment0("End of Col/Row Major ordering transform")

    writer.vgprPool.checkIn(tmpVgpr)
    writer.sgprPool.checkIn(sgprLocalIndex)

    return module

###################################################################################################
# SpaceFillCurvesSimpleImpl:
# Computes Hilbert/Morton ordering for a sub partition of C
#
###################################################################################################
def SpaceFillCurveSimpleImpl(writer, kernel, sgprIndex, sgprGridY, sgprGridX, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, orderID):

    module = Module()

    sgprLocalIndex   = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_sgprLocalIndex")

    # Stores GridY/GridX values, since tmp vgprs, since these will need to be updated.
    sgprNumTilesMN    = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillCurveSimpleImpl_sgprNumTilesMN")
    sgprNumTilesM     = sgprNumTilesMN
    sgprNumTilesN     = sgprNumTilesMN + 1
    module.add(SMovB64(dst=sgpr(sgprNumTilesM,2), src=sgpr(sgprGridY,2)))

    # Calculate local index for this order, and update cumulativedenom
    module.add(OrderingPreamble(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN, sgprCumulativeDenominator, sgprLocalIndex, lvl))
    # Init local XY offsets to 0
    module.add(SMovB64(dst=sgpr(sgprLocalY,2), src=0))

    tmpSgprCurDir        = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_tmpSgprCurDir")
    sgprNumTilesMN1      = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillCurveSimpleImpl_sgprNumTilesMN1")
    sgprNumTilesM1      = sgprNumTilesMN1
    sgprNumTilesN1      = sgprNumTilesMN1 + 1
    sgprNumTilesM2       = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_sgprNumTilesM2")
    sgprNumTilesN2       = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_sgprNumTilesN2")

    tmpSgpr = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_tmpSgpr")

    block0 = [sgprNumTilesM1, sgprNumTilesN1]
    block1 = [sgprNumTilesM2, sgprNumTilesN1]
    block2 = [sgprNumTilesM1, sgprNumTilesN2]
    block3 = [sgprNumTilesM2, sgprNumTilesN2]

    def blockXYOffset(block):
      if block == block0:
        return [0,0]
      elif block == block1:
        return [sgprNumTilesM1, 0]
      elif block == block2:
        return [0, sgprNumTilesN1]
      elif block == block3:
        return [sgprNumTilesM1, sgprNumTilesN1]

    directions = []
    directionBlocks = []
    directionNewDir = []
    directionLabels = []

    if orderID == 2:
      directions = [
        "HilbertWalkNCC",
        "HilbertWalkN",
        "HilbertWalkSCC",
        "HilbertWalkS",
        "HilbertWalkECC",
        "HilbertWalkE",
        "HilbertWalkWCC",
        "HilbertWalkW",
      ]
      directionBlocks = [
        [block0, block1, block3, block2], # NCC
        [block2, block3, block1, block0], # N
        [block3, block2, block0, block1], # SCC
        [block1, block0, block2, block3], # S
        [block2, block0, block1, block3], # ECC
        [block3, block1, block0, block2], # E
        [block0, block1, block3, block2], # WCC
        [block1, block3, block2, block0], # W
      ]
      directionNewDir = [
        [directions[7], directions[0], directions[0], directions[5]], #NCC
        [directions[4], directions[1], directions[1], directions[6]], #N
        [directions[6], directions[2], directions[2], directions[4]], #SCC
        [directions[5], directions[3], directions[3], directions[7]], #S
        [directions[1], directions[4], directions[4], directions[3]], #ECC
        [directions[2], directions[5], directions[5], directions[0]], #E
        [directions[3], directions[6], directions[6], directions[1]], #WCC
        [directions[0], directions[7], directions[7], directions[2]], #W
      ]
    elif orderID == 3:
      # Z-Walk
      directions = ["MortonZ"]
      directionBlocks = [
        [block0, block2, block1, block3],
      ]
    elif orderID == 4:
      # ReverseN-Walk
      directions = ["MortonRN"]
      directionBlocks = [
        [block0, block1, block2, block3],
      ]
    elif orderID == 5:
      # U-Walk
      directions = ["MortonU"]
      directionBlocks = [
        [block0, block1, block3, block2],
      ]

    # Generate labels for each direction
    for i in range(0, len(directions)):
      directionLabels.append(Label((writer.labels.getUniqueNamePrefix(directions[i])), comment=""))

    # assign numeric values for each directions
    for i in range(0, len(directions)):
      module.add(ValueSet(directions[i], i, format=1))

    if len(directions) > 1:
      module.add(SMovB32(dst=sgpr(tmpSgprCurDir), src=directions[0]))

    # Begin SFC

    labelStartWhile = Label(writer.labels.getUniqueNamePrefix("SpaceFillingCurveWalkStartWhile"), comment="")
    labelEndWhile = Label(writer.labels.getUniqueNamePrefix("SpaceFillingCurveWalkEndWhile"), comment="")

    module.add(labelStartWhile)
    module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(sgprNumTilesM), src1=sgpr(sgprNumTilesN)))
    module.add(SCmpGtU32(src0=sgpr(tmpSgpr), src1=1, comment="M * N > bkM * bkN"))
    module.add(SCBranchSCC0(labelName=labelEndWhile.getLabelName(), comment=""))

    ###########################################
    # Body of loop
    ###########################################

    # Compute M = M1 + M2, N = N1 + N2, the dims of the four subparitions
    sgprNumTilesL  = [sgprNumTilesM, sgprNumTilesN]
    sgprNumTilesL1 = [sgprNumTilesM1, sgprNumTilesN1]
    sgprNumTilesL2 = [sgprNumTilesM2, sgprNumTilesN2]
    for i in range(2):
        # For each dim compute:
        #   L1 = L == bit_floor(L) ? L / 2 : bit_floor(L)
        #   L2 = L - L1
        dc = 'M' if i == 0 else 'N'
        module.addComment0("Computing %s1, %s2: %s1 + %s2 = %s"%(dc,dc,dc,dc,dc))
        module.add(SFlbitI32B32(dst=sgpr(tmpSgpr), src=sgpr(sgprNumTilesL[i]), comment="bit_floor(%s)"%dc))
        module.add(SSubU32(dst=sgpr(tmpSgpr), src0=31, src1=sgpr(tmpSgpr), comment="bit_floor(%s)"%dc))
        module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=1, shiftHex=sgpr(tmpSgpr), comment="bit_floor(%s)"%dc))

        module.add(SLShiftRightB32(dst=sgpr(sgprNumTilesL1[i]), src=sgpr(sgprNumTilesL[i]), shiftHex=1, comment="%s1 = %s / 2"%(dc,dc)))

        module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=sgpr(sgprNumTilesL[i]), comment="%s == bit_floor(%s) ?"%(dc, dc)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesL1[i]), src0=sgpr(sgprNumTilesL1[i]), src1=sgpr(tmpSgpr), comment="%s == bit_floor(%s) ? %s / 2 : bit_floor(%s)"%(dc,dc,dc,dc)))
        module.add(SSubU32(dst=sgpr(sgprNumTilesL2[i]), src0=sgpr(sgprNumTilesL[i]), src1=sgpr(sgprNumTilesL1[i]), comment="%s2 = %s - %s1"%(dc,dc,dc)))

    if len(directions) > 1:
        for i in range(0, len(directions)):
            module.add(SCmpEQU32(src0=sgpr(tmpSgprCurDir), src1=directions[i], comment=""))
            module.add(SCBranchSCC1(labelName=directionLabels[i].getLabelName()))

    for i in range(0, len(directions)):
        if len(directions) > 1:
            module.addComment0("Code-branch for %s"%directions[i])
            module.add(directionLabels[i])
        block = directionBlocks[i]
        # check which subpartition sgprLocalIndex belongs to and dispatch to that block.
        for j in range(0, 4):
            # Label to next block partition
            label = Label((writer.labels.getUniqueNamePrefix(directions[i]+"_block%u"%(j+1))), comment="")
            # Update sgprLocalIndex, by subtracting tile partition sizes
            if j > 0:
                module.add(SSubU32(dst=sgpr(sgprLocalIndex), src0=sgpr(sgprLocalIndex), src1=sgpr(tmpSgpr), comment="Update serial idx: subtract block-%u"%j))
            module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(block[j][0]), src1=sgpr(block[j][1])))
            if j < 3:
                module.add(SCmpGeU32(sgpr(sgprLocalIndex), sgpr(tmpSgpr), comment=""))
                module.add(SCBranchSCC1(labelName=label.getLabelName(), comment=""))
            if block[j][1] == block[j][0] + 1 and block[j][0] % 2 == 0:
                module.add(SMovB64(dst=sgpr(sgprNumTilesM,2), src=sgpr(block[j][0],2), comment="Update M/N"))
            else:
                module.add(SMovB32(dst=sgpr(sgprNumTilesM), src=sgpr(block[j][0]), comment="Update M"))
                module.add(SMovB32(dst=sgpr(sgprNumTilesN), src=sgpr(block[j][1]), comment="Update N"))
            curBlockOffset = blockXYOffset(directionBlocks[i][j])
            if curBlockOffset[0] != 0:
                module.add(SAddU32(dst=sgpr(sgprLocalY), src0=sgpr(sgprLocalY), src1=sgpr(curBlockOffset[0]), comment="Update idX"))
            if curBlockOffset[1] != 0:
                module.add(SAddU32(dst=sgpr(sgprLocalX), src0=sgpr(sgprLocalX), src1=sgpr(curBlockOffset[1]), comment="Update idY"))
            if len(directions) > 1:
                module.add(SMovB32(dst=sgpr(tmpSgprCurDir), src=directionNewDir[i][j], comment="Update direction"))
            module.add(SBranch(labelName=labelStartWhile.getLabelName()))
            if j < 3:
                module.add(label)

    module.add(labelEndWhile)


    writer.sgprPool.checkIn(tmpSgpr)
    writer.sgprPool.checkIn(tmpSgprCurDir)
    writer.sgprPool.checkIn(sgprNumTilesMN)
    writer.sgprPool.checkIn(sgprNumTilesMN1)
    writer.sgprPool.checkIn(sgprNumTilesM2)
    writer.sgprPool.checkIn(sgprNumTilesN2)
    writer.sgprPool.checkIn(sgprLocalIndex)

    return module

def FusedA2AWgRemap(writer, kernel):
    """Emit the segment-first workgroup remap: (wg0, wg1) -> (m, j).

        A = AM_tiles,  t = wg0 + wg1*N0,  S = A*N1,  u = t-S,  L = N0-A
        t <  S:  m, j = t % A,      t // A          (PUSH segment)
        t >= S:  m, j = A + u % L,  u // L          (local segment)

    Lifts the PUSH segment (M-tiles [0, A)) out of its per-token-tile bands into
    one run at the front of the dispatch order.  Within each segment m stays the
    fast axis, which preserves the band-internal locality the identity mapping
    had and keeps the in-flight work-groups spread across all dst_ranks, so every
    SDMA queue stays busy.

    Bijective on [0,N0) x [0,N1), which is what leaves the counter grain and
    FusedTotalWGs untouched.  Correctness therefore does not depend on the
    hardware dispatching in t order -- only the benefit does.

    Precondition: A <= N0, enforced by the AM <= M check in the GemmA2AShape
    predicate (with AM % MT0 == 0 and M % MT0 == 0 making
    both quotients exact).

    Placed in graWorkGroup after DefaultWGM, ahead of every consumer of
    WorkGroup0/1.  The three s_cselect_b32 must stay glued to the compare: a
    stray SCC write in between selects from a dead condition, which is still a
    bijection, so the numerics stay correct and only the dispatch order -- the
    entire point -- is wrong.

    Under a workgroup cluster the map runs on cluster coordinates (N0/Cs, N1/Ck,
    A/Cs) and each work-group keeps its position in the cluster.  It is skipped
    at runtime unless N0 and A are multiples of Cs and N1 of Ck, and not emitted
    when Cs or Ck is not a power of two.

    With ClusterAIDMapping it replaces ClusterAIDRemap: AID a takes the M half
    [a*A/2, (a+1)*A/2) of the PUSH segment and [A + a*L/2, A + (a+1)*L/2) of the
    local segment, and runs the map above on its own dispatch index
    (c // 8)*4 + xcc % 4.  Needs Cx*Cy % 8 == 0 and A, Cx even in clusters;
    otherwise the clusters are ordered as without ClusterAIDMapping.
    """
    module = Module("FusedA2AWgRemap")

    cs, ck = kernel["ClusterDim"]
    cluster = clusterEnabled(kernel["ClusterDim"])
    if cluster and (cs & (cs - 1) or ck & (ck - 1)):
        return module
    aidMap = cluster and kernel["ClusterAIDMapping"] != -1

    layout = fusedA2AKernArgLayout()
    fusedBase = writer.states.fusedA2AKernArgBase
    log2mt0 = int(log2(kernel["MacroTile0"]))

    module.addComment1("fused-A2A: lift the PUSH segment to the front of the dispatch order")

    sA = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_A", preventOverflow=False)
    sT = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_t", preventOverflow=False)
    sS = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_S", preventOverflow=False)
    sL = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_L", preventOverflow=False)
    sU = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_u", preventOverflow=False)
    # sW = PUSH width of one dispatch stream, sX = aid
    sW = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_w", preventOverflow=False) if aidMap else sA
    sX = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_aid", preventOverflow=False) if aidMap else None

    # A = FusedAM >> log2(MT0) -- the same expression as the epilogue's PUSH gate
    # (emitFusedA2AGate). Deriving it differently would split the grid at one
    # boundary and classify PUSH/local at another.
    module.add(writer.argLoader.loadKernArg(sA, "KernArgAddress",
        sgprOffset=hex(fusedBase + layout["FusedAM"]), dword=1))
    if cluster:
        log2cs, log2ck = int(log2(cs)), int(log2(ck))
        labelEnd = Label(writer.labels.getNameInc("FusedA2AWgRemapEnd"), "")
        module.add(SWaitCnt(kmcnt=0, comment="wait FusedAM for the WG remap"))
        module.add(SLShiftRightB32(dst=sgpr(sA), shiftHex=log2mt0, src=sgpr(sA),
                                   comment="A = AM_tiles = FusedAM >> log2(MT0=%u)" % kernel["MacroTile0"]))
        module.add(SOrB32(dst=sgpr(sT), src0=sgpr("NumWorkGroups0"), src1=sgpr(sA)))
        module.add(SAndB32(dst=sgpr(sT), src0=sgpr(sT), src1=hex(cs - 1), comment="(N0 | A) % Cs"))
        module.add(SAndB32(dst=sgpr(sU), src0=sgpr("NumWorkGroups1"), src1=hex(ck - 1), comment="N1 % Ck"))
        module.add(SOrB32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sU)))
        module.add(SCmpEQU32(src0=sgpr(sT), src1=0, comment="grid and PUSH segment are whole clusters?"))
        module.add(SCBranchSCC0(labelName=labelEnd.getLabelName()))
        module.add(SLShiftRightB32(dst=sgpr(sA), shiftHex=log2cs, src=sgpr(sA), comment="A in clusters"))
        module.add(SLShiftRightB32(dst=sgpr(sL), shiftHex=log2cs, src=sgpr("NumWorkGroups0"), comment="Cx"))
        module.add(SLShiftRightB32(dst=sgpr(sS), shiftHex=log2ck, src=sgpr("NumWorkGroups1"), comment="Cy"))
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=log2ck, src=sgpr("WorkGroup1"), comment="cy"))
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sL), comment="t = cy*Cx ..."))
        module.add(SLShiftRightB32(dst=sgpr(sU), shiftHex=log2cs, src=sgpr("WorkGroup0"), comment="cx"))
        module.add(SAddU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sU),
                           comment="... + cx (cluster dispatch index)"))
        module.add(SAndB32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=hex(cs - 1), comment="peer x"))
        module.add(SAndB32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=hex(ck - 1), comment="peer y"))
        if aidMap:
            labelOrder = Label(writer.labels.getNameInc("FusedA2AWgRemapOrder"), "")
            numXCC, xccPerAID = 8, 4
            module.add(SMulI32(dst=sgpr(sW), src0=sgpr(sL), src1=sgpr(sS), comment="Nc = Cx*Cy"))
            module.add(SAndB32(dst=sgpr(sW), src0=sgpr(sW), src1=hex(numXCC - 1), comment="Nc % 8"))
            module.add(SOrB32(dst=sgpr(sX), src0=sgpr(sA), src1=sgpr(sL)))
            module.add(SAndB32(dst=sgpr(sX), src0=sgpr(sX), src1=hex(1), comment="(A | Cx) % 2"))
            module.add(SOrB32(dst=sgpr(sW), src0=sgpr(sW), src1=sgpr(sX)))
            module.add(SCmpEQU32(src0=sgpr(sW), src1=0, comment="each AID can take half of both segments?"))
            module.add(SMovB32(dst=sgpr(sW), src=sgpr(sA), comment="PUSH width = A"))
            module.add(SMovB32(dst=sgpr(sX), src=0, comment="aid = 0"))
            module.add(SCBranchSCC0(labelName=labelOrder.getLabelName()))
            module.add(SSendMsgRtnB32(dst=sgpr(sX), src=135, comment="MSG_RTN_GET_SE_AID_ID, [31:16] = XCC"))
            module.add(SWaitCnt(kmcnt=0, comment="wait SE_AID_ID"))
            module.add(SLShiftRightB32(dst=sgpr(sX), shiftHex=16, src=sgpr(sX)))
            module.add(SAndB32(dst=sgpr(sX), src0=sgpr(sX), src1=hex(numXCC - 1), comment="xcc from hardware"))
            module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=int(log2(numXCC)), src=sgpr(sT), comment="c // 8"))
            module.add(SLShiftLeftB32(dst=sgpr(sT), shiftHex=int(log2(xccPerAID)), src=sgpr(sT), comment="(c // 8) * 4"))
            module.add(SAndB32(dst=sgpr(sU), src0=sgpr(sX), src1=hex(xccPerAID - 1), comment="xcc % 4"))
            module.add(SAddU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sU),
                               comment="t = (c // 8)*4 + xcc % 4 (dispatch index inside the AID)"))
            module.add(SLShiftRightB32(dst=sgpr(sX), shiftHex=int(log2(xccPerAID)), src=sgpr(sX), comment="aid"))
            module.add(SLShiftRightB32(dst=sgpr(sW), shiftHex=1, src=sgpr(sW), comment="PUSH width = A/2"))
            module.add(SLShiftRightB32(dst=sgpr(sL), shiftHex=1, src=sgpr(sL), comment="Cx/2"))
            module.add(labelOrder)
        module.add(SMulI32(dst=sgpr(sS), src0=sgpr(sW), src1=sgpr(sS),
                           comment="S = A*Cy (size of the PUSH segment)"))
        module.add(SSubU32(dst=sgpr(sL), src0=sgpr(sL), src1=sgpr(sW),
                           comment="L = Cx-A (clusters along M in the local segment)"))
    else:
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr("NumWorkGroups0"), src1=sgpr("WorkGroup1"),
                           comment="t = wg1*N0 ..."))
        module.add(SAddU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr("WorkGroup0"),
                           comment="... + wg0 (linear dispatch index)"))
        module.add(SWaitCnt(kmcnt=0, comment="wait FusedAM for the WG remap"))
        module.add(SLShiftRightB32(dst=sgpr(sA), shiftHex=log2mt0, src=sgpr(sA),
                                   comment="A = AM_tiles = FusedAM >> log2(MT0=%u)" % kernel["MacroTile0"]))
        module.add(SMulI32(dst=sgpr(sS), src0=sgpr(sA), src1=sgpr("NumWorkGroups1"),
                           comment="S = A*N1 (size of the PUSH segment)"))
        module.add(SSubU32(dst=sgpr(sL), src0=sgpr("NumWorkGroups0"), src1=sgpr(sA),
                           comment="L = N0-A (M-tiles in the local segment)"))
    module.add(SSubU32(dst=sgpr(sU), src0=sgpr(sT), src1=sgpr(sS),
                       comment="u = t-S (wraps when t<S; that value is discarded)"))

    # The one SCC write the selects consume. Nothing may come between.
    module.add(SCmpLtU32(src0=sgpr(sT), src1=sgpr(sS), comment="t < S? (PUSH segment)"))
    module.add(SCSelectB32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sU),
                           comment="dividend = t if PUSH else u"))
    module.add(SCSelectB32(dst=sgpr(sL), src0=sgpr(sW), src1=sgpr(sL),
                           comment="divisor = A if PUSH else L"))
    module.add(SCSelectB32(dst=sgpr(sS), src0=0, src1=sgpr(sA),
                           comment="base = 0 if PUSH else A"))
    if aidMap:
        module.add(SMulI32(dst=sgpr(sX), src0=sgpr(sX), src1=sgpr(sL), comment="aid * divisor"))
        module.add(SAddU32(dst=sgpr(sS), src0=sgpr(sS), src1=sgpr(sX), comment="base += this AID's half"))

    # j = dividend / divisor, m = dividend % divisor. One instance, shared.
    tmpVgpr = writer.vgprPool.checkOutAligned(4, 2, "fusedA2AWgRemap_div")
    module.add(scalarUInt24DivideAndRemainder(
        qReg=sU if cluster else "WorkGroup1", dReg=sT, divReg=sL, rReg=sA if cluster else "WorkGroup0",
        tmpVgprRes=ContinuousRegister(idx=tmpVgpr, size=4),
        wavewidth=kernel["WavefrontSize"], doRemainder=True))
    writer.vgprPool.checkIn(tmpVgpr)

    if cluster:
        module.add(SAddU32(dst=sgpr(sA), src0=sgpr(sA), src1=sgpr(sS),
                           comment="m += base (local segment starts at A)"))
        module.add(SLShiftLeftB32(dst=sgpr(sA), shiftHex=log2cs, src=sgpr(sA), comment="m * Cs"))
        module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sA),
                           comment="WorkGroup0 = m * Cs + peer x"))
        module.add(SLShiftLeftB32(dst=sgpr(sU), shiftHex=log2ck, src=sgpr(sU), comment="j * Ck"))
        module.add(SAddU32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=sgpr(sU),
                           comment="WorkGroup1 = j * Ck + peer y"))
        module.add(labelEnd)
    else:
        module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sS),
                           comment="m += base (local segment starts at A)"))

    if aidMap:
        writer.sgprPool.checkIn(sX)
        writer.sgprPool.checkIn(sW)
    writer.sgprPool.checkIn(sU)
    writer.sgprPool.checkIn(sL)
    writer.sgprPool.checkIn(sS)
    writer.sgprPool.checkIn(sT)
    writer.sgprPool.checkIn(sA)
    return module

def FusedRSWgRemap(writer, kernel):
    """Emit the FusedA2A=GemmRS map from the dispatch index u to the tile and FusedRSDst.

        R = N0/Cs,  segBands = (N1/Ck)/W,  P = R*(W-1)*segBands,  q, m = u // R, u % R
        u <  P:  b, o = q // (W-1), q % (W-1),  dst = (myRank+1+o) % W,  band = dst*segBands + b
        u >= P:  band = myRank*segBands + q - (W-1)*segBands,  dst = -1
        WorkGroup0 = m*Cs + peer x,  WorkGroup1 = band*Ck + peer y,  FusedRSDst = dst

    u = (WorkGroup0 >> log2(Cs)) + R*(WorkGroup1 >> log2(Ck)) under a cluster, else
    WorkGroup1*N0 + WorkGroup0. Also latches FusedCounterPtr, FusedTokenTiles = segBands and
    FusedNShard = segBands*MT1*Ck = N/W.
    """
    cs, ck = kernel["ClusterDim"]
    cluster = clusterEnabled(kernel["ClusterDim"])
    log2cs, log2ck = int(log2(cs)), int(log2(ck))
    mt1 = kernel["MacroTile1"]

    layout = fusedA2AKernArgLayout()
    fusedBase = writer.states.fusedA2AKernArgBase

    module = Module("FusedRSWgRemap")
    module.addComment1("fused-RS: tile from the dispatch index, PUSH units before RECV units")

    sRank = writer.sgprPool.checkOutAligned(2, 2, tag="fusedRSWgRemap_rankW", preventOverflow=False)
    sW = sRank + 1
    sU = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_u", preventOverflow=False)
    sQ = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_q", preventOverflow=False)
    sB = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_b", preventOverflow=False)
    sO = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_o", preventOverflow=False)
    sX = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_x", preventOverflow=False)
    sT = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_t", preventOverflow=False)
    sR = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_R", preventOverflow=False) \
        if cluster else "NumWorkGroups0"
    sC = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_bands", preventOverflow=False) \
        if cluster else "NumWorkGroups1"
    sM = writer.sgprPool.checkOut(1, tag="fusedRSWgRemap_m", preventOverflow=False) \
        if cluster else "WorkGroup0"

    module.add(SLoadB64(dst=sgpr(sRank, 2), base=sgpr("KernArgAddress", 2),
                        soffset=hex(fusedBase + layout["FusedMyRank"]), comment="FusedMyRank, FusedW"))
    module.add(SLoadB64(dst=sgpr("FusedCounterPtr", 2), base=sgpr("KernArgAddress", 2),
                        soffset=hex(fusedBase + layout["counter_ptr"]), comment="counter_ptr"))
    if cluster:
        module.add(SLShiftRightB32(dst=sgpr(sR), shiftHex=log2cs, src=sgpr("NumWorkGroups0"),
                                   comment="R = N0 / Cs (dispatch units per band)"))
        module.add(SLShiftRightB32(dst=sgpr(sC), shiftHex=log2ck, src=sgpr("NumWorkGroups1"),
                                   comment="bands = N1 / Ck"))
        module.add(SLShiftRightB32(dst=sgpr(sU), shiftHex=log2ck, src=sgpr("WorkGroup1"), comment="cy"))
        module.add(SMulI32(dst=sgpr(sU), src0=sgpr(sU), src1=sgpr(sR), comment="u = cy*R ..."))
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=log2cs, src=sgpr("WorkGroup0"), comment="cx"))
        module.add(SAddU32(dst=sgpr(sU), src0=sgpr(sU), src1=sgpr(sT),
                           comment="... + cx (cluster dispatch index)"))
        module.add(SAndB32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=hex(cs - 1), comment="peer x"))
        module.add(SAndB32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=hex(ck - 1), comment="peer y"))
    else:
        module.add(SMulI32(dst=sgpr(sU), src0=sgpr("NumWorkGroups0"), src1=sgpr("WorkGroup1"),
                           comment="u = wg1*N0 ..."))
        module.add(SAddU32(dst=sgpr(sU), src0=sgpr(sU), src1=sgpr("WorkGroup0"),
                           comment="... + wg0 (dispatch index)"))
    module.add(SWaitCnt(kmcnt=0, comment="wait FusedMyRank, FusedW and counter_ptr"))

    tmpVgpr = writer.vgprPool.checkOutAligned(4, 2, "fusedRSWgRemap_div")
    tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=4)
    wavewidth = kernel["WavefrontSize"]
    module.add(scalarUInt24DivideAndRemainder(
        qReg="FusedTokenTiles", dReg=sC, divReg=sW, rReg=sT, tmpVgprRes=tmpVgprRes,
        wavewidth=wavewidth, doRemainder=False))
    module.add(SLShiftLeftB32(dst=sgpr("FusedNShard"), shiftHex=int(log2(mt1 * ck)), src=sgpr("FusedTokenTiles"),
                              comment="segN = segBands * (MT1=%u) * (Ck=%u)" % (mt1, ck)))
    module.add(scalarUInt24DivideAndRemainder(
        qReg=sQ, dReg=sU, divReg=sR, rReg=sM, tmpVgprRes=tmpVgprRes, wavewidth=wavewidth))
    module.add(SSubU32(dst=sgpr(sX), src0=sgpr(sW), src1=1, comment="W-1"))
    module.add(SMaxU32(dst=sgpr(sT), src0=sgpr(sX), src1=1, comment="max(W-1, 1)"))
    module.add(scalarUInt24DivideAndRemainder(
        qReg=sB, dReg=sQ, divReg=sT, rReg=sO, tmpVgprRes=tmpVgprRes, wavewidth=wavewidth))
    writer.vgprPool.checkIn(tmpVgpr)

    module.add(SMulI32(dst=sgpr(sX), src0=sgpr(sX), src1=sgpr("FusedTokenTiles"),
                       comment="(W-1)*segBands (PUSH bands)"))
    module.add(SSubU32(dst=sgpr(sQ), src0=sgpr(sQ), src1=sgpr(sX),
                       comment="q - (W-1)*segBands"))
    module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sRank), src1=sgpr("FusedTokenTiles"), comment="myRank*segBands"))
    module.add(SAddU32(dst=sgpr(sQ), src0=sgpr(sQ), src1=sgpr(sT), comment="own band"))
    module.add(SAddU32(dst=sgpr(sO), src0=sgpr(sO), src1=sgpr(sRank), comment="myRank+o ..."))
    module.add(SAddU32(dst=sgpr(sO), src0=sgpr(sO), src1=1, comment="... + 1"))
    module.add(SSubU32(dst=sgpr(sT), src0=sgpr(sO), src1=sgpr(sW)))
    module.add(SCmpGeU32(src0=sgpr(sO), src1=sgpr(sW)))
    module.add(SCSelectB32(dst=sgpr(sO), src0=sgpr(sT), src1=sgpr(sO), comment="dst = (myRank+1+o) % W"))
    module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sO), src1=sgpr("FusedTokenTiles"), comment="dst*segBands"))
    module.add(SAddU32(dst=sgpr(sB), src0=sgpr(sB), src1=sgpr(sT), comment="PUSH band"))
    module.add(SMulI32(dst=sgpr(sX), src0=sgpr(sX), src1=sgpr(sR), comment="P = R*(W-1)*segBands"))

    band = sB if cluster else "WorkGroup1"
    module.add(SCmpLtU32(src0=sgpr(sU), src1=sgpr(sX), comment="u < P? (PUSH)"))
    module.add(SCSelectB32(dst=sgpr(band), src0=sgpr(sB), src1=sgpr(sQ),
                           comment="band = PUSH band if PUSH else own band"))
    module.add(SCSelectB32(dst=sgpr("FusedRSDst"), src0=sgpr(sO), src1=-1,
                           comment="FusedRSDst = dst if PUSH else -1"))
    if cluster:
        module.add(SLShiftLeftB32(dst=sgpr(sM), shiftHex=log2cs, src=sgpr(sM), comment="m * Cs"))
        module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sM),
                           comment="WorkGroup0 = m * Cs + peer x"))
        module.add(SLShiftLeftB32(dst=sgpr(sB), shiftHex=log2ck, src=sgpr(sB), comment="band * Ck"))
        module.add(SAddU32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=sgpr(sB),
                           comment="WorkGroup1 = band * Ck + peer y"))
        writer.sgprPool.checkIn(sM)
        writer.sgprPool.checkIn(sC)
        writer.sgprPool.checkIn(sR)

    for s in (sT, sX, sO, sB, sQ, sU, sRank):
        writer.sgprPool.checkIn(s)
    return module
