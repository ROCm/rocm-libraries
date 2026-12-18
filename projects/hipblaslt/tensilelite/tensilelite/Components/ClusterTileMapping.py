# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared spatial block geometry and logical-worker/physical-peer boundaries."""

from rocisa.code import Module, Label
from rocisa.container import sgpr, ContinuousRegister
from rocisa.instruction import SAddU32, SAndB32, SCSelectB32, SCMovB32, SCmpEQU32, SCmpGeU32, SLShiftLeftB32, SLShiftRightB32, SMinU32, SMovB32, SMulI32, SSubU32, SWaitCnt
from rocisa.functions import scalarUInt32DivideAndRemainder, scalarStaticDivideAndRemainder
from ..Common import log2, isPow2, persistentSpatialCluster
import contextlib


# Cluster extents (Cs, Ck and Cs*Ck) are generation-time constants. A power of
# two keeps the shift or mask; any other extent multiplies, or divides through
# scalarStaticDivideAndRemainder, which needs an even-aligned pair of scratch
# SGPRs. That divide is exact for dividends below 2^33 / divisor, 2^29 padded
# tiles for the largest cluster of 16 work-groups.

def clusterPow2(kernel):
    """Whether Cs and Ck are both powers of two, so no scratch pair is needed."""
    cs, ck = kernel["ClusterDim"]
    return isPow2(cs) and isPow2(ck)

def clusterDivTmp(writer, kernel, tag):
    """Scratch pair for the divides of a cluster with an axis that is not a power of two."""
    if clusterPow2(kernel):
        return contextlib.nullcontext()
    return writer.allocTmpSgpr(2, 2, tag=tag)

def _imm(value, asHex):
    return hex(value) if asHex else value

def clusterMul(module, dst, src, factor, comment="", asHex=True):
    """dst = src * factor. src is an operand."""
    if isPow2(factor):
        module.add(SLShiftLeftB32(dst=sgpr(dst), shiftHex=_imm(log2(factor), asHex), src=src, comment=comment))
    else:
        module.add(SMulI32(dst=sgpr(dst), src0=src, src1=_imm(factor, asHex), comment=comment))

def clusterDiv(module, dst, src, divisor, divTmp, comment="", asHex=True):
    """dst = src // divisor. src is an SGPR; dst may be src."""
    if isPow2(divisor):
        module.add(SLShiftRightB32(dst=sgpr(dst), shiftHex=_imm(log2(divisor), asHex), src=sgpr(src), comment=comment))
    else:
        if comment:
            module.addComment0(comment)
        module.add(scalarStaticDivideAndRemainder(qReg=dst, rReg=-1, dReg=src, divisor=divisor, tmpSgprRes=divTmp, doRemainder=0))

def clusterRem(module, dst, src, divisor, divTmp, comment="", asHex=True):
    """dst = src % divisor. src is an SGPR and is kept; dst must not be src."""
    if isPow2(divisor):
        module.add(SAndB32(dst=sgpr(dst), src0=sgpr(src), src1=_imm(divisor - 1, asHex), comment=comment))
    else:
        assert dst != src
        if comment:
            module.addComment0(comment)
        module.add(scalarStaticDivideAndRemainder(qReg=divTmp.idx + 1, rReg=dst, dReg=src, divisor=divisor, tmpSgprRes=divTmp))


class ClusterTileMapping:
    @staticmethod
    def blockCount(writer, kernel, dstSgpr, *, paddedPeers=False):
        cs, ck = kernel["ClusterDim"]
        module = Module("DataParallel cluster computeTotalTiles")
        with writer.allocTmpSgpr(1, tag="ClusterTotalTiles") as tmp, \
             clusterDivTmp(writer, kernel, "ClusterTotalTilesDiv") as divTmp:
            module.add(SAddU32(dst=sgpr(dstSgpr), src0=sgpr("NumWorkGroups0"), src1=hex(cs - 1)))
            clusterDiv(module, dstSgpr, dstSgpr, cs, divTmp, comment="blocksM = ceil(nwg0 / Cs)")
            module.add(SAddU32(dst=sgpr(tmp.idx), src0=sgpr("NumWorkGroups1"), src1=hex(ck - 1)))
            clusterDiv(module, tmp.idx, tmp.idx, ck, divTmp, comment="blocksN = ceil(nwg1 / Ck)")
            module.add(SMulI32(dst=sgpr(dstSgpr), src0=sgpr(dstSgpr), src1=sgpr(tmp.idx), comment="blocks = blocksM * blocksN"))
        for i in range(kernel['ProblemType']['NumIndicesC'] - kernel['ProblemType']['NumIndicesFree']):
            batchIdx = kernel['ProblemType']['NumIndicesFree'] + i
            module.add(SMulI32(dst=sgpr(dstSgpr), src0=sgpr(dstSgpr), src1=sgpr('SizesFree+%u' % batchIdx), comment='blocks *= batch dim %u' % i))
        if paddedPeers:
            clusterMul(module, dstSgpr, sgpr(dstSgpr), cs * ck, comment="totalTiles = blocks * Cs*Ck")
        return module

    @staticmethod
    def materialize(writer, kernel, sTmp, *, peer=None):
        cs, ck = kernel["ClusterDim"]
        module = Module("DataParallel cluster tileIndexToWorkGroup")
        module.addComment0("Map cluster-block index to wg0/1/2")
        with writer.allocTmpSgpr(4, tag="ClusterTileMapping") as tmp, \
             clusterDivTmp(writer, kernel, "ClusterTileMappingDiv") as divTmp:
            sPeer, sBlocksM, sBlocksMN, sRem = tmp.idx, tmp.idx + 1, tmp.idx + 2, tmp.idx + 3
            if peer is None:
                clusterRem(module, sPeer, sTmp, cs * ck, divTmp, comment="peer = index % (Cs*Ck)")
                clusterDiv(module, sTmp, sTmp, cs * ck, divTmp, comment="block = index / (Cs*Ck)")
            else:
                module.add(SMovB32(dst=sgpr(sPeer), src=sgpr(peer), comment="spatial peer of this logical worker"))
            module.add(SAddU32(dst=sgpr(sBlocksM), src0=sgpr("NumWorkGroups0"), src1=hex(cs - 1)))
            clusterDiv(module, sBlocksM, sBlocksM, cs, divTmp, comment="blocksM = ceil(nWG0 / Cs)")
            module.add(SAddU32(dst=sgpr(sBlocksMN), src0=sgpr("NumWorkGroups1"), src1=hex(ck - 1)))
            clusterDiv(module, sBlocksMN, sBlocksMN, ck, divTmp, comment="blocksN = ceil(nWG1 / Ck)")
            module.add(SMulI32(dst=sgpr(sBlocksMN), src0=sgpr(sBlocksMN), src1=sgpr(sBlocksM), comment="blocks per batch"))
            tmpVgpr = writer.vgprPool.checkOut(2, 'div')
            tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
            module.add(scalarUInt32DivideAndRemainder(qReg='WorkGroup2', dReg=sTmp, divReg=sBlocksMN, rReg=sRem, tmpVgprRes=tmpVgprRes, wavewidth=kernel['WavefrontSize'], doRemainder=True, comment='block // blocksM*blocksN'))
            module.add(scalarUInt32DivideAndRemainder(qReg='WorkGroup1', dReg=sRem, divReg=sBlocksM, rReg='WorkGroup0', tmpVgprRes=tmpVgprRes, wavewidth=kernel['WavefrontSize'], doRemainder=True, comment='block // blocksM'))
            tmpVgprRes = None
            writer.vgprPool.checkIn(tmpVgpr)
            clusterMul(module, "WorkGroup0", sgpr("WorkGroup0"), cs, comment="blockM * Cs")
            clusterRem(module, sRem, sPeer, cs, divTmp, comment="peerX")
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sRem), comment="M tile = blockM*Cs + peerX"))
            clusterMul(module, "WorkGroup1", sgpr("WorkGroup1"), ck, comment="blockN * Ck")
            clusterDiv(module, sPeer, sPeer, cs, divTmp, comment="peerY")
            module.add(SAddU32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=sgpr(sPeer), comment="N tile = blockN*Ck + peerY"))
        # ClusterAIDRemap moves the block first, then clamps at its new position.
        from .WorkGroupMappingAlgos import persistentClusterAIDRemap
        if not persistentClusterAIDRemap(kernel):
            module.add(ClusterTileMapping.clampPhantomTile(writer, kernel))
        module.addSpaceLine()
        return module

    @staticmethod
    def clampPhantomTile(writer, kernel):
        """Flag a peer past the tile edge as a phantom tile and clamp it to the edge tile.

        A peer past the tile edge of a boundary block still issues the same multicast
        loads as its partners, so it aliases the edge tile and only skips the store.
        """
        module = Module("DataParallel cluster clampPhantomTile")
        module.add(SCmpGeU32(src0=sgpr("WorkGroup0"), src1=sgpr("NumWorkGroups0"), comment="M tile past the edge?"))
        module.add(SCSelectB32(dst=sgpr("PersistentPhantomTile"), src0=1, src1=0))
        module.add(SCmpGeU32(src0=sgpr("WorkGroup1"), src1=sgpr("NumWorkGroups1"), comment="N tile past the edge?"))
        module.add(SCMovB32(dst=sgpr("PersistentPhantomTile"), src=1, comment="phantom tile: compute, do not store"))
        with writer.allocTmpSgpr(1, tag="ClusterPhantomClamp") as tmp:
            module.add(SSubU32(dst=sgpr(tmp.idx), src0=sgpr("NumWorkGroups0"), src1=1))
            module.add(SMinU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(tmp.idx), comment="clamp M tile to the edge"))
            module.add(SSubU32(dst=sgpr(tmp.idx), src0=sgpr("NumWorkGroups1"), src1=1))
            module.add(SMinU32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=sgpr(tmp.idx), comment="clamp N tile to the edge"))
        return module

    @staticmethod
    def skipPhantomCompletion(writer, kernel):
        module = Module("DataParallel skipPhantomTileStore")
        if not persistentSpatialCluster(kernel):
            return module
        # Phantom tiles bypass the store path's wait. Drain epilogue scalar loads
        # before the next tile reuses their destination SGPRs for TDM descriptors.
        module.add(SWaitCnt(kmcnt=0, comment="drain epilogue kernarg loads before the next tile"))
        module.add(SCmpEQU32(src0=sgpr("PersistentPhantomTile"), src1=0, comment="phantom tiles skip the store"))
        module.add(writer.longBranchScc0(Label("PersistentLoopClose", ""), posNeg=1))
        return module

    @staticmethod
    def physicalSlot(kernel, dst, logicalProducer):
        """Lift a logical reduction partner without changing tree arithmetic."""
        module = Module("Cluster physical partial slot")
        cs, cn = kernel["ClusterDim"]
        clusterMul(module, dst, logicalProducer, cs * cn, comment="producer cluster * peers", asHex=False)
        module.add(SAddU32(dst=sgpr(dst), src0=sgpr(dst), src1=sgpr("StreamKClusterPeer"),
                           comment="physical partial slot = cluster * peers + peer"))
        return module
