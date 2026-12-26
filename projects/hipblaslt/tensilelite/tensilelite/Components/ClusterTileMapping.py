# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared spatial block geometry and logical-worker/physical-peer boundaries."""

from rocisa.code import Module, Label
from rocisa.container import sgpr, ContinuousRegister
from rocisa.instruction import SAddU32, SAndB32, SCSelectB32, SCMovB32, SCmpEQU32, SCmpGeU32, SLShiftLeftB32, SLShiftRightB32, SMinU32, SMovB32, SMulI32, SSubU32, SWaitCnt
from rocisa.functions import scalarUInt32DivideAndRemainder
from ..Common import log2, persistentSpatialCluster
from .TileDecode import udiv32


class ClusterTileMapping:
    @staticmethod
    def blockCount(writer, kernel, dstSgpr, *, paddedPeers=False):
        cs, ck = kernel["ClusterDim"]
        module = Module("DataParallel cluster computeTotalTiles")
        module.add(SAddU32(dst=sgpr(dstSgpr), src0=sgpr("NumWorkGroups0"), src1=hex(cs - 1)))
        module.add(SLShiftRightB32(dst=sgpr(dstSgpr), shiftHex=hex(log2(cs)), src=sgpr(dstSgpr), comment="blocksM = ceil(nwg0 / Cs)"))
        with writer.allocTmpSgpr(1, tag="ClusterTotalTiles") as tmp:
            module.add(SAddU32(dst=sgpr(tmp.idx), src0=sgpr("NumWorkGroups1"), src1=hex(ck - 1)))
            module.add(SLShiftRightB32(dst=sgpr(tmp.idx), shiftHex=hex(log2(ck)), src=sgpr(tmp.idx), comment="blocksN = ceil(nwg1 / Ck)"))
            module.add(SMulI32(dst=sgpr(dstSgpr), src0=sgpr(dstSgpr), src1=sgpr(tmp.idx), comment="blocks = blocksM * blocksN"))
        for i in range(kernel['ProblemType']['NumIndicesC'] - kernel['ProblemType']['NumIndicesFree']):
            batchIdx = kernel['ProblemType']['NumIndicesFree'] + i
            module.add(SMulI32(dst=sgpr(dstSgpr), src0=sgpr(dstSgpr), src1=sgpr('SizesFree+%u' % batchIdx), comment='blocks *= batch dim %u' % i))
        if paddedPeers:
            module.add(SLShiftLeftB32(dst=sgpr(dstSgpr), shiftHex=hex(log2(cs * ck)), src=sgpr(dstSgpr), comment="totalTiles = blocks * Cs*Ck"))
        return module

    @staticmethod
    def materialize(writer, kernel, sTmp, *, peer=None,
                    dst=("WorkGroup0", "WorkGroup1", "WorkGroup2", "PersistentPhantomTile"),
                    execFree=False):
        """Cluster-block index in sTmp -> dst (wg0, wg1, batch, phantom).

        With execFree (the PAP record decode, DataParallel.decodeTileInto) the
        divides are TileDecode.udiv32: no EXEC write and no branch, so the decode
        can be a leaf the scheduler hides in a WMMA stream (PersistentLoop.papDecodeLeaf).
        Otherwise they are the rocisa divide, as at the head and in StreamK.
        """
        cs, ck = kernel["ClusterDim"]
        wg0, wg1, wg2, phantom = dst
        module = Module("DataParallel cluster tileIndexToWorkGroup")
        module.addComment0("Map cluster-block index to wg0/1/2")
        with writer.allocTmpSgpr(4, tag="ClusterTileMapping") as tmp:
            sPeer, sBlocksM, sBlocksMN, sRem = tmp.idx, tmp.idx + 1, tmp.idx + 2, tmp.idx + 3
            if peer is None:
                module.add(SAndB32(dst=sgpr(sPeer), src0=sgpr(sTmp), src1=hex(cs * ck - 1), comment="peer = index % (Cs*Ck)"))
                module.add(SLShiftRightB32(dst=sgpr(sTmp), shiftHex=hex(log2(cs * ck)), src=sgpr(sTmp), comment="block = index / (Cs*Ck)"))
            else:
                module.add(SMovB32(dst=sgpr(sPeer), src=sgpr(peer), comment="spatial peer of this logical worker"))
            module.add(SAddU32(dst=sgpr(sBlocksM), src0=sgpr("NumWorkGroups0"), src1=hex(cs - 1)))
            module.add(SLShiftRightB32(dst=sgpr(sBlocksM), shiftHex=hex(log2(cs)), src=sgpr(sBlocksM), comment="blocksM = ceil(nWG0 / Cs)"))
            module.add(SAddU32(dst=sgpr(sBlocksMN), src0=sgpr("NumWorkGroups1"), src1=hex(ck - 1)))
            module.add(SLShiftRightB32(dst=sgpr(sBlocksMN), shiftHex=hex(log2(ck)), src=sgpr(sBlocksMN), comment="blocksN = ceil(nWG1 / Ck)"))
            module.add(SMulI32(dst=sgpr(sBlocksMN), src0=sgpr(sBlocksMN), src1=sgpr(sBlocksM), comment="blocks per batch"))
            tmpVgpr = writer.vgprPool.checkOut(2, 'udiv32' if execFree else 'div')
            if execFree:
                module.add(udiv32(wg2, sRem, sTmp, sBlocksMN, tmpVgpr, sTmp, comment='block // blocksM*blocksN'))
                module.add(udiv32(wg1, wg0, sRem, sBlocksM, tmpVgpr, sTmp, comment='block // blocksM'))
            else:
                tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
                module.add(scalarUInt32DivideAndRemainder(qReg=wg2, dReg=sTmp, divReg=sBlocksMN, rReg=sRem, tmpVgprRes=tmpVgprRes, wavewidth=kernel['WavefrontSize'], doRemainder=True, comment='block // blocksM*blocksN'))
                module.add(scalarUInt32DivideAndRemainder(qReg=wg1, dReg=sRem, divReg=sBlocksM, rReg=wg0, tmpVgprRes=tmpVgprRes, wavewidth=kernel['WavefrontSize'], doRemainder=True, comment='block // blocksM'))
                tmpVgprRes = None
            writer.vgprPool.checkIn(tmpVgpr)
            module.add(SLShiftLeftB32(dst=sgpr(wg0), shiftHex=hex(log2(cs)), src=sgpr(wg0), comment="blockM * Cs"))
            module.add(SAndB32(dst=sgpr(sRem), src0=sgpr(sPeer), src1=hex(cs - 1), comment="peerX"))
            module.add(SAddU32(dst=sgpr(wg0), src0=sgpr(wg0), src1=sgpr(sRem), comment="M tile = blockM*Cs + peerX"))
            module.add(SLShiftLeftB32(dst=sgpr(wg1), shiftHex=hex(log2(ck)), src=sgpr(wg1), comment="blockN * Ck"))
            module.add(SLShiftRightB32(dst=sgpr(sPeer), shiftHex=hex(log2(cs)), src=sgpr(sPeer), comment="peerY"))
            module.add(SAddU32(dst=sgpr(wg1), src0=sgpr(wg1), src1=sgpr(sPeer), comment="N tile = blockN*Ck + peerY"))
        # ClusterAIDRemap moves the block first, then clamps at its new position. It
        # runs on WorkGroup0/1 in DefaultWGM, so the PAP record decode never takes it
        # (papNgllDecodeUnsupportedReason).
        from .WorkGroupMappingAlgos import persistentClusterAIDRemap
        if not persistentClusterAIDRemap(kernel):
            module.add(ClusterTileMapping.clampPhantomTile(writer, kernel, wg0, wg1, phantom))
        else:
            assert not execFree, "the cluster AID remap has no EXEC-free decode"
        module.addSpaceLine()
        return module

    @staticmethod
    def clampPhantomTile(writer, kernel, wg0="WorkGroup0", wg1="WorkGroup1", phantom="PersistentPhantomTile"):
        """Flag a peer past the tile edge as a phantom tile and clamp it to the edge tile.

        A peer past the tile edge of a boundary block still issues the same multicast
        loads as its partners, so it aliases the edge tile and only skips the store.
        The PAP record decode passes its own wg0, wg1 and phantom registers.
        """
        module = Module("DataParallel cluster clampPhantomTile")
        module.add(SCmpGeU32(src0=sgpr(wg0), src1=sgpr("NumWorkGroups0"), comment="M tile past the edge?"))
        module.add(SCSelectB32(dst=sgpr(phantom), src0=1, src1=0))
        module.add(SCmpGeU32(src0=sgpr(wg1), src1=sgpr("NumWorkGroups1"), comment="N tile past the edge?"))
        module.add(SCMovB32(dst=sgpr(phantom), src=1, comment="phantom tile: compute, do not store"))
        with writer.allocTmpSgpr(1, tag="ClusterPhantomClamp") as tmp:
            module.add(SSubU32(dst=sgpr(tmp.idx), src0=sgpr("NumWorkGroups0"), src1=1))
            module.add(SMinU32(dst=sgpr(wg0), src0=sgpr(wg0), src1=sgpr(tmp.idx), comment="clamp M tile to the edge"))
            module.add(SSubU32(dst=sgpr(tmp.idx), src0=sgpr("NumWorkGroups1"), src1=1))
            module.add(SMinU32(dst=sgpr(wg1), src0=sgpr(wg1), src1=sgpr(tmp.idx), comment="clamp N tile to the edge"))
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
        module.add(SLShiftLeftB32(dst=sgpr(dst), src=logicalProducer,
                                  shiftHex=log2(cs * cn), comment="producer cluster * peers"))
        module.add(SAddU32(dst=sgpr(dst), src0=sgpr(dst), src1=sgpr("StreamKClusterPeer"),
                           comment="physical partial slot = cluster * peers + peer"))
        return module
