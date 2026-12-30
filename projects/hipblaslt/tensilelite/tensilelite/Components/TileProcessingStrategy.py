# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Persistent tile-processing contracts, geometry, and full-K processing."""

from dataclasses import dataclass
from typing import Optional
from rocisa.code import Module, Label
from rocisa.container import sgpr, vgpr
from rocisa.instruction import VMovB32, SBranch, SAndB32, SCSelectB32, SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SCmpLtU32, SMaxI32, SMovB32, SMulI32, SSubU32
from rocisa.functions import scalarStaticDivideAndRemainder, BranchIfNotZero
from ..Common import clusterEnabled, persistentSpatialCluster
from ..Component import Component
from ..ExecutionPolicy import isPersistentDataParallel
import abc
from .Subtile.SubtileLREmit import localReadResetOffsetsSubtile
from .WorkAssignment import StaticPartition
from .ClusterTileMapping import ClusterTileMapping
from .TileDecode import udiv32

@dataclass(frozen=True)
class TileWork:
    """Codegen view; names refer to existing registers, never a device struct."""
    tile: str
    k_start: Optional[str] = None
    k_end: Optional[str] = None
    completion_identity: tuple = ()

    def borrowedIdentity(self, kernel):
        """Registers materializing another tile may borrow until compute resumes."""
        names = ["WorkGroup0", "WorkGroup1", "WorkGroup2"]
        names.extend(name for name in (self.k_start, self.k_end) if name is not None)
        if kernel["SpaceFillingAlgo"]:
            names.append(self.tile)
        names.extend(self.completion_identity)
        return names

class TileProcessingStrategy(Component):
    """Interpret assigned work, compute K bounds and choose completion behavior."""
    emitsParallelReductionSgprAliases = False
    borrowsSrdWsInEpilogue = False
    emitsWorkspaceReductionBpe = False
    requiresWorkspaceReductionStorePath = False
    keepsConstantsInSgpr = False
    supportsSubtileImpl = True

    def tileWork(self, kernel):
        return TileWork("PersistentTileID")

    def prefetchEligibility(self, writer, kernel, skip):
        return Module("Full tile allows persistent prefetch")

    def skipPhantomTileStore(self, writer, kernel):
        return Module("No phantom tiles")

    def usesArrivalFixup(self, writer, kernel):
        """True when the last arriving part fixes split tiles up
        (StreamK.emitArrival). The partials path then re-enters the
        store, so registers checked out before storeBranches stay live across
        writePartials."""
        return False

    def usesDynamicParallel(self, writer, kernel):
        """True when split tiles of the dynamic work queue can be reduced in
        parallel by the PostGSU kernel (StreamKHybrid)."""
        return False

    @abc.abstractmethod
    def __call__(self):
        pass

    def computeTotalTiles(self, writer, kernel, dstSgpr):
        module = Module('Persistent computeTotalTiles')
        module.add(SMulI32(dst=sgpr(dstSgpr), src0=sgpr('NumWorkGroups0'), src1=sgpr('NumWorkGroups1'), comment='totalTiles = nwg0 * nwg1'))
        for i in range(kernel['ProblemType']['NumIndicesC'] - kernel['ProblemType']['NumIndicesFree']):
            batchIdx = kernel['ProblemType']['NumIndicesFree'] + i
            module.add(SMulI32(dst=sgpr(dstSgpr), src0=sgpr(dstSgpr), src1=sgpr('SizesFree+%u' % batchIdx), comment='totalTiles *= batch dim %u' % i))
        return module

    def fusesTileMapWithWGM(self, kernel):
        """True when tileIndexToWorkGroup only splits off the batch and leaves the in-batch tile index in
        WorkGroup1 for DefaultWGM(tileInWg1=True), which then finishes the tile map together with WGM."""
        return False

    def tileIndexToWorkGroup(self, writer, kernel, sTmp):
        module = Module('Persistent tileIndexToWorkGroup')
        module.addComment0('Map persistent tile index to wg0/1/2')
        module.add(SMulI32(dst=sgpr(sTmp + 1), src0=sgpr('NumWorkGroups0'), src1=sgpr('NumWorkGroups1'), comment='Total tiles'))
        vTmp = writer.vgprPool.checkOut(2, 'udiv32')
        # SGPR scratch: WorkGroup1, then the dead tile index; both are rewritten here.
        module.add(udiv32('WorkGroup2', sTmp + 2, sTmp, sTmp + 1, vTmp, 'WorkGroup1', comment='TileID // nWG0*nWG1'))
        if kernel['SpaceFillingAlgo']:
            module.add(SMovB32(dst=sgpr('PersistentTileID'), src=sgpr(sTmp + 2), comment=''))
        module.add(udiv32('WorkGroup1', 'WorkGroup0', sTmp + 2, 'NumWorkGroups0', vTmp, sTmp, comment='TileID // nWG0'))
        writer.vgprPool.checkIn(vTmp)
        module.addSpaceLine()
        return module

class DataParallel(TileProcessingStrategy):
    """Persistent full-K tiles with deterministic grid-stride assignment."""
    kernel = {"TileProcessingStrategy": "DataParallel", "WorkAssignment": "StaticGrid"}

    def __call__(self):
        raise NotImplementedError

    def tileWork(self, kernel):
        # PAP materializes the next cluster block before this tile's store.
        # Preserve whether the current peer is real along with its coordinates.
        completion = ("PersistentPhantomTile",) if persistentSpatialCluster(kernel) else ()
        return TileWork("PersistentTileID", completion_identity=completion)

    def persistentTileRegisters(self, kernel):
        return ["PersistentPhantomTile"] if persistentSpatialCluster(kernel) else []

    def persistentWorkspaceRegisters(self, kernel):
        return []

    def staticPartition(self):
        return StaticPartition("NextTile", "TotalTiles", "PersistentGrid", "NextTile", tile_units=True)

    def computeTotalTiles(self, writer, kernel, dstSgpr):
        if persistentSpatialCluster(kernel):
            return ClusterTileMapping.blockCount(writer, kernel, dstSgpr, paddedPeers=True)
        return super().computeTotalTiles(writer, kernel, dstSgpr)

    def fusesTileMapWithWGM(self, kernel):
        # Between materializeTile and DefaultWGM, WorkGroup1 holds the in-batch tile index, not an N-tile,
        # so nothing there may read it: GSU divides it at runtime, the space-filling walk and
        # ReuseAcrossPersistent need the plain tile coordinates, and cluster kernels never run the
        # work-group-unit WGM.
        # Read with the "off" defaults: Solution.plainLaunchUnmet also asks this of pre-tuned logic-loaded states.
        return (kernel.get("UseSubtileImpl", False) and isPersistentDataParallel(kernel)
                and not clusterEnabled(kernel.get("ClusterDim", [1, 1])) and not kernel.get("SpaceFillingAlgo")
                and not kernel.get("ReuseAcrossPersistent") and kernel.get("GlobalSplitU", 0) == 0)

    def tileIndexToWorkGroup(self, writer, kernel, sTmp):
        if persistentSpatialCluster(kernel):
            return ClusterTileMapping.materialize(writer, kernel, sTmp)
        if self.fusesTileMapWithWGM(kernel):
            # PlainLaunch publishes BatchSizeEqual == 1, so every tile is in batch 0.
            return self.splitBatch(writer, sTmp, singleBatch=bool(kernel.get("PlainLaunch")))
        return super().tileIndexToWorkGroup(writer, kernel, sTmp)

    def splitBatch(self, writer, sTmp, singleBatch=False):
        """WorkGroup2 = batch of the tile in sTmp, WorkGroup1 = its index within the batch.

        Batch 0 is every tile of a single-batch problem, so it skips the divide. With singleBatch the
        problem is known to have one batch, so the tile is also never compared with the tiles per batch.
        """
        module = Module('Persistent splitBatch')
        module.addComment0('Map persistent tile index to wg2 and the in-batch tile index in wg1')
        if singleBatch:
            module.add(SMovB32(dst=sgpr('WorkGroup1'), src=sgpr(sTmp), comment='In-batch tile index'))
            module.add(SMovB32(dst=sgpr('WorkGroup2'), src=0, comment='Batch 0'))
            module.addSpaceLine()
            return module
        module.add(SMulI32(dst=sgpr(sTmp + 1), src0=sgpr('NumWorkGroups0'), src1=sgpr('NumWorkGroups1'), comment='Tiles per batch'))
        module.add(SCmpLtU32(src0=sgpr(sTmp), src1=sgpr(sTmp + 1), comment='Tile is in batch 0'))
        module.add(SMovB32(dst=sgpr('WorkGroup1'), src=sgpr(sTmp), comment='In-batch tile index'))
        module.add(SMovB32(dst=sgpr('WorkGroup2'), src=0, comment='Batch 0'))
        inBatch0 = Label(writer.labels.getNameInc('PersistentBatch0'), '')
        module.add(SCBranchSCC1(labelName=inBatch0.getLabelName()))
        vTmp = writer.vgprPool.checkOut(2, 'udiv32')
        module.add(udiv32('WorkGroup2', 'WorkGroup1', sTmp, sTmp + 1, vTmp, sTmp + 2, comment='TileID // tilesPerBatch'))
        writer.vgprPool.checkIn(vTmp)
        module.add(inBatch0)
        module.addSpaceLine()
        return module

    def skipPhantomTileStore(self, writer, kernel):
        return ClusterTileMapping.skipPhantomCompletion(writer, kernel)

    def materializeTile(self, writer, kernel, tile, tPA, tPB, skipLroReset=False):
        """Set local-read offsets and workgroup coordinates for an assigned tile.

        Reset the local-read offsets when prefetching requires it, then convert
        the linear output tile ID to WorkGroup0/1/2 (including the batch).
        StaticGrid owns the NextTile cursor, the ID of the next tile to process,
        and advances it by PersistentGrid. This method leaves the cursor intact
        so prefetch can also map a reserved tile without consuming it.
        """
        module = Module("DataParallel materializeTile")
        # deferLdsAddrs rebuilds the local-read offsets from scratch at ShadowInitStart.
        if kernel["PrefetchGlobalRead"] and not skipLroReset and not writer.states.deferLdsAddrs:
            if kernel["UseSubtileImpl"]:
                module.add(localReadResetOffsetsSubtile(writer, kernel))
            else:
                module.add(writer.localReadResetOffsets(kernel, tPA))
                if kernel["ProblemType"]["MXBlockA"] and "MX" in tPA:
                    module.add(writer.localReadResetOffsets(kernel, tPA["MX"]))
                if kernel["ProblemType"]["MXBlockB"] and "MX" in tPB:
                    module.add(writer.localReadResetOffsets(kernel, tPB["MX"]))
                module.add(writer.localReadResetOffsets(kernel, tPB))
        with writer.allocTmpSgpr(3, 2, "PersistentTileMapping") as tmp:
            module.add(SMovB32(dst=sgpr(tmp.idx), src=sgpr(tile), comment="Assigned output tile"))
            module.add(self.tileIndexToWorkGroup(writer, kernel, tmp.idx))
        return module

    def prefetchAcrossPersistentSetupNextTile(self, writer, kernel, tPA, tPB, skipLroReset=False):
        from ..Components.WorkGroupMappingAlgos import DefaultWGM, SpaceFillingCurveWalk
        module = self.materializeTile(writer, kernel, self.staticPartition().cursor, tPA, tPB, skipLroReset=skipLroReset)
        if kernel["SpaceFillingAlgo"]:
            writer.states.WGMTransformLevels = len(kernel["SpaceFillingAlgo"])
            module.add(SpaceFillingCurveWalk(writer, kernel, "WGM"))
        else:
            module.add(DefaultWGM(writer, kernel, "WGM", tileInWg1=self.fusesTileMapWithWGM(kernel)))
        return module

    def calculateLoopNumIter(self, writer, kernel, loopCounterName, loopIdx, tmpSgprInfo):
        module = Module('Persistent Common calculateLoopNumIter')
        module.add(SMovB32(dst=sgpr(loopCounterName), src=sgpr("ItersPerTile"), comment="Full-tile K loop count"))
        # The scheduling ABI reserves one iteration for K=0 so every output
        # tile is visited. Its compute loop must still skip the empty sum.
        module.add(SCmpEQU32(src0=sgpr("SizesSum+%u" % writer.states.unrollIdx), src1=0, comment="Empty summation"))
        module.add(SCSelectB32(dst=sgpr(loopCounterName), src0=0, src1=sgpr(loopCounterName), comment="K=0 still stores the tile but issues no compute"))
        alphaLabel2 = Label(writer.labels.getNameInc('PersistentAlphaCheck'), '')
        module.add(BranchIfNotZero('Alpha', kernel['ProblemType']['ComputeDataType'].toEnum(), alphaLabel2))
        module.add(SMovB32(dst=sgpr(loopCounterName), src=0, comment='Skip iterations'))
        module.add(alphaLabel2)
        if not kernel['NoTailLoop']:
            tmpSgpr = tmpSgprInfo.idx
            unrollIdx = writer.states.unrollIdx
            loopChar = writer.states.indexChars[kernel['ProblemType']['IndicesSummation'][unrollIdx]]
            assert kernel['DepthU'] % 2 == 0
            maxUnit = writer.states.tailloopInNllmaxUnit
            if not (writer.states.tailloopInNll and maxUnit == 1):
                if kernel['DepthU'] & kernel['DepthU'] - 1 == 0:
                    module.add(scalarStaticDivideAndRemainder(qReg=tmpSgpr, rReg=tmpSgpr + 1, dReg='SizesSum+%u' % unrollIdx, divisor=kernel['DepthU'], tmpSgprRes=None, doRemainder=2))
                else:
                    with writer.allocTmpSgpr(4, tag='calculateLoopNumIterCommon_tmpSgpr1') as tmpSgpr1:
                        module.add(scalarStaticDivideAndRemainder(qReg=tmpSgpr, rReg=tmpSgpr + 1, dReg='SizesSum+%u' % unrollIdx, divisor=kernel['DepthU'], tmpSgprRes=tmpSgpr1, doRemainder=2))
                module.add(SCmpEQU32(src0=sgpr(tmpSgpr + 1), src1=0, comment='numIter%s == 0' % loopChar))
                module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=0, src1=1, comment='check if size uses tail loop'))
                if writer.states.tailloopInNll and maxUnit > 1:
                    module.add(SAndB32(dst=sgpr(tmpSgpr + 2), src0=sgpr('SizesSum+%u' % unrollIdx), src1=maxUnit - 1, comment='if summation is not multiple of %u, skip tailloopInNll' % maxUnit))
                    module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=0, comment='do not decrement in tailloopInNll case'))
                module.add(SSubU32(dst=sgpr(loopCounterName), src0=sgpr(loopCounterName), src1=sgpr(tmpSgpr), comment='Adjust loop counter for tail loop'))
                module.add(SMaxI32(dst=sgpr(loopCounterName), src0=sgpr(loopCounterName), src1=0, comment='Avoid setting negative value to loopCounter'))
        return module

    def computeLoadSrd(self, writer, kernel, tP, sTmp):
        module = Module("DataParallel computeLoadSrd")
        return module


    def computeStoreSrdStart(self, writer, kernel):
        module = Module("DataParallel computeStoreSrdStart")
        return module


    def graAddresses(self, writer, kernel, tP, vTmp):
        module = Module("DataParallel graAddresses")

        tc = tP["tensorChar"]
        module.add(VMovB32(dst=vgpr(vTmp+0), src=sgpr("Address%s+0" % tc)))
        module.add(VMovB32(dst=vgpr(vTmp+1), src=sgpr("Address%s+1" % tc)))

        return module


    def declareStaggerParms(self, writer, kernel):
        module = Module("DataParallel declareStaggerParms")
        return module


    def tailLoopNumIter(self, writer, kernel, loopCounter):
        module = Module("DataParallel tailLoopNumIter")
        return module


    def storeBranches(self, writer, kernel, partialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct):
        module = Module("DataParallel storeBranches")
        return module


    def writePartials(self, writer, kernel, partialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct, endLabel):
        module = Module("DataParallel writePartials")
        return module


    def initializeSrdAddressFlagsCheck(self, GeneralBatchedGemmSrdInitiation):
        module = Module("DataParallel initializeSrdAddressFlagsCheck")
        module.add(SBranch(labelName=GeneralBatchedGemmSrdInitiation.getLabelName(), comment="General Batched GEMM, Srd initialized to 0"))
        return module


    def routeToGeneralBatchedOrStridedBatched(self, writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel):
        module = Module("DataParallel routeToGeneralBatchedOrStridedBatched")
        if kernel["ProblemType"]["SupportUserArgs"]:
            writer.cmpNamedArgTypeEq(module, 3, "ArgType == 3 for General Batched GEMM")
            module.add(SCBranchSCC0(labelName=stridedBatchedGemmLoad.getLabelName()))
            module.add(SBranch(labelName=generalBatchedGemmLoad.getLabelName(),
                               comment="General batched output uses the pointer array"))
        return module


    def kernelEnd(self, writer, kernel):
        module = Module("DataParallel kernelEnd")
        return module
