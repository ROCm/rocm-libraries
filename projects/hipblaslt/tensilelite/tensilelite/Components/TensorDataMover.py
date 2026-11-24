from ..Component import TensorDataMover
from ..Common.DataType import DataType
from ..Common import INDEX_CHARS
from .TDMFuse import tdmWaveComponents
from typing import Mapping, Optional
from rocisa.code import Module, Label
# Instructions are imported via the ir facade (see ../ir.py): a pure passthrough
# to rocisa except for names in ir._MIGRATED, which become call-time dispatchers
# so the TDM address/descriptor block can build logical-IR leaves inside a
# logical_region() on gfx1250. Non-migrated names here stay the real rocisa class.
from ..ir import SMovB32, SMovB64, SOrB32, SAndB32, SLShiftLeftB32, \
    SLShiftRightB32, SAddU32, SAddCU32, SMulI32, SBranch, SCBranchSCC1, SCSelectB32, TensorLoadToLds, \
    TensorStoreFromLds, VReadfirstlaneB32, SSubU32
from ..ir import logical_region, maybe_logical_leaf
from rocisa.container import sgpr, vgpr, RegisterContainer, ContinuousRegister, MemTokenData, TENSORModifiers
from rocisa.functions import scalarMultiply64Bpe
from math import log2, ceil, prod
from ..Common.MxScaleLayout import mxFreeTile, mulScaleRows, mxTdmMSplitStride, mxTdmTileM, mxSegmentSplit
# from ..KernelWriterAssembly import KernelWriterAssembly



class TensorDataMoverLoad(TensorDataMover):
    kernel = {"TDMInst": 3}
    asmCaps = {"HasTDM": True}
    GROUP0_NUM_SGPR = 4
    GROUP1_NUM_SGPR = 8
    GROUP2_NUM_SGPR = 4
    GROUP3_NUM_SGPR = 4
    mem_token = None

    def setMemToken(self, mem_token: list[int]):
        self.mem_token = mem_token

    def __call__(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping):
        pass

    def mulScaleKRowPitch(self, writer: "KernelWriterAssembly", kernel: Mapping, tc: str, tIdx: int,
                          dstSgpr: int | str, comment: str) -> Module:
        """dst *= K-row pitch of an MX scale tensor (see mulScaleRows)."""
        mxTile = mxFreeTile(kernel, tc)
        size = sgpr(f"Size{INDEX_CHARS[tIdx]}")
        if mxTile == 1:
            return mulScaleRows(sgpr(dstSgpr), sgpr(dstSgpr), size, mxTile, comment=comment)
        with writer.allocTmpSgpr(1, tag="TDM_mxsKRowPitch") as rows:
            return mulScaleRows(sgpr(dstSgpr), sgpr(dstSgpr), size, mxTile, sgpr(rows.idx), comment)

    def gsuIterOffset(self, writer: "KernelWriterAssembly", kernel: Mapping, tc: str, dstSgpr: int | str) -> Module:
        """Index of the first unroll iteration owned by this GSU group.

        GSUC==0 interleaves the K chunks over the groups, so group g starts at
        chunk g.  GSUC==1 hands each group one contiguous K block, so group g
        starts after every iteration claimed by groups 0..g-1.  GlobalReadIncs
        (Components/GSU.graIncrements) switches its stride on the same bit, so
        this must agree with it or the group walks the wrong K range.

        Emitted as a branch to keep the GSUC==0 case free of the division.
        """
        mod = Module("TDM GSU iter offset")
        gsucLabel    = Label(writer.labels.getNameInc(f"TDM_GSUC_{tc}"), "")
        gsucLabelEnd = Label(writer.labels.getNameInc(f"TDM_GSUC_{tc}_End"), "")
        mod.add(SAndB32(sgpr(dstSgpr), sgpr("GSU"), hex(0x8000), "SCC = (GSUC == 1) ?"))
        mod.add(SCBranchSCC1(labelName=gsucLabel.getLabelName(), comment="branch if GSUC == 1"))
        mod.add(SMovB32(sgpr(dstSgpr), sgpr("GSUSumIdx"), "gsuIterOffset = GSUSumIdx"))
        mod.add(SBranch(gsucLabelEnd.getLabelName()))
        mod.add(gsucLabel)
        with writer.allocTmpSgpr(3, tag="TDM_gsuIterOffset") as tmpSgprRes:
            numIterSgpr = tmpSgprRes.idx + 2
            if kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]:
                # tail folding: GSU distributes ceil(K / DepthU) k-tiles (the partial one included)
                mod.add(SAddU32(dst=sgpr(numIterSgpr), src0=sgpr("SizesSum"), src1=kernel["DepthU"] - 1, \
                    comment="TailFolding: SizesSum + DepthU - 1"))
                mod.add(SLShiftRightB32(dst=sgpr(numIterSgpr), src=sgpr(numIterSgpr), \
                    shiftHex=int(log2(kernel["DepthU"])), \
                    comment="TailFolding: numIterL = ceil(SizesSum / DepthU(%u))"%kernel["DepthU"]))
            else:
                mod.add(SLShiftRightB32(dst=sgpr(numIterSgpr), src=sgpr("SizesSum"), \
                    shiftHex=int(log2(kernel["DepthU"])), \
                    comment="numIterL = SizesSum / DepthU(%u)"%kernel["DepthU"]))
            mod.add(writer.calculateLoopNumIterOffsetGsu(kernel, numIterSgpr, \
                ContinuousRegister(idx=tmpSgprRes.idx, size=2)))
            mod.add(SMovB32(sgpr(dstSgpr), sgpr(tmpSgprRes.idx), \
                "gsuIterOffset = accumulatedNumOfLoopCounterL"))
        mod.add(gsucLabelEnd)
        return mod

    @staticmethod
    def swizzledTileStride(tp: Mapping, dstSgprIdx: int, mt: int, bpe: float) -> Module:
        """Bytes between consecutive macro-tiles of a swizzled-TDM operand.

        The host lays the operand out densely as [tile/MI, paddedK/swzK, ..., MI, ...] with
        paddedK = alignUp(SizeL, padK) and ignores the leading-dimension stride, so one
        macro-tile spans MT * paddedK elements rather than MT * Stride{tc}{free}.
        """
        mod = Module("swizzled-TDM tile stride")
        padK = tp["swzGeom"].padK
        mod.add(SAddU32(sgpr(dstSgprIdx), sgpr("SizeL"), padK - 1, f"paddedK = SizeL + padK({padK})-1"))
        mod.add(SAndB32(sgpr(dstSgprIdx), sgpr(dstSgprIdx), hex(0xFFFFFFFF & ~(padK - 1)), "paddedK = alignUp(SizeL, padK)"))
        mod.add(SMulI32(sgpr(dstSgprIdx), sgpr(dstSgprIdx), round(mt * bpe), f"swizzled tile stride = paddedK * MT({mt}) * bpe({bpe})"))
        return mod

    def calculateStartAddr(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping, sgprAddr: int | str) -> Module:
        mod = Module()
        tc: str = tp["tensorChar"]
        tlu: int = tp["tlu"]
        tIdx: int = 0 if tp["isA"] else 1
        if kernel["ProblemType"]["Sparse"] and tp["isM"]:
            # Metadata follows the sparse tensor's free dimension, but A/B data tensors
            # keep their normal A->WG0 and B->WG1 mapping. Remapping data tensors here
            # would request nonexistent strides such as StrideA1J or StrideB0I.
            tIdx = 0 if kernel["ProblemType"]["Sparse"] == 1 else 1
        bpe: float = tp["bpeGR"] if not tp["isM"] else 0.25
        assert bpe > 0, "bpe must > 0"
        tileStride: str | RegisterContainer = writer.strideRef(tc, tIdx)
        unrollSummation = [i for i in tp["ia"] if i in kernel["ProblemType"]["IndicesSummation"]]
        tdmSeparateStride: str | RegisterContainer = writer.strideRef(tc, unrollSummation[-1]) if tlu else writer.strideRef(tc, tIdx)
        if tp["isM"]:
            ia = kernel["ProblemType"]["IndexAssignmentsMetadata"]
            sgprStrideName: str = f"Stride{tc}{writer.states.indexChars[ia[1]]}"
        sgprWorkgroupName: str = f"WorkGroup{tIdx}"
        vgprThreadIdName: str = "Serial"
        #TODO: temp hack
        numWaves: int = kernel["NumWaves"]
        wavelen: int = kernel["WavefrontSize"]
        mt: int = kernel["MacroTile0"] if tIdx == 0 else kernel["MacroTile1"]
        # The wave offset shrinks only when the split cuts the wave's axis.
        _geo = writer.tdmSplitGeometry(kernel, tp)
        tdmSplit: int = _geo.factor
        waveSplitDiv: int = _geo.rowCountDivisor
        du: int = kernel["DepthU"]
        if "MXS" in tc:
            subTc0 = tc[3]
            depthU: int = kernel["DepthU"] // kernel["ProblemType"][f"MXBlock{subTc0}"]
        else:
            depthU: int = kernel["DepthU"]

        if (kernel["ProblemType"]["Sparse"] == 1 and tp["isA"]) or (kernel["ProblemType"]["Sparse"] == 2 and tp["isB"]) or tp["isM"]:
            depthU = depthU // 2

        gsuOffsetBytes: int = round(depthU * bpe)

        mod.addComment(f"TDM calc start addr of {tc}")

        with writer.allocTmpSgpr(3, tag="TensorDataMoverLoad_tmpSgprRes") as tmpSgprRes:
            tmpSgprIdx = tmpSgprRes.idx
            waveOffsetSgprIdx = tmpSgprRes.idx + 2
            mod.add(SMovB64(sgpr(tmpSgprIdx, 2), 0))
            if tp['isM']:
                if not kernel["ProblemType"]["MetadataLayout"]:
                    mod.add(SMovB32(sgpr(tmpSgprIdx), sgpr("SizeL"), "stride = sizeL"))
                    mod.add(SLShiftRightB32(sgpr(tmpSgprIdx), hex(3), sgpr(tmpSgprIdx), "stride = SizeL / 2 (sparse) / 4 (bpe = 0.25)"))
                    mod.add(SMulI32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx), round(mt), f"stride *= MT({mt})"))
                else:
                    mod.add(SMovB32(sgpr(tmpSgprIdx), mt, f"stride = MT({mt})"))
            elif tp.get("isSwizzledTDM"):
                mod.add(self.swizzledTileStride(tp, tmpSgprIdx, mt, bpe))
            else:
                mod.add(SMulI32(sgpr(tmpSgprIdx), tileStride, round(mt * bpe), f"stride * MT({mt}) * bpe({bpe})"))
            mod.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx+1), sgpr(tmpSgprIdx), sgpr(sgprWorkgroupName), comment="*= wgId"))
            #add wave offset
            if tp['isM']:
                waveSepMetadata = writer.isTdmWaveSeparated(kernel)
                metaNumWaves = numWaves // 2 if waveSepMetadata else numWaves
                mod.add(VReadfirstlaneB32(sgpr(waveOffsetSgprIdx), vgpr(vgprThreadIdName), "first tId"))
                mod.add(SLShiftRightB32(sgpr(waveOffsetSgprIdx), ceil(log2(wavelen)), sgpr(waveOffsetSgprIdx), f"wId=fTid // {wavelen}"))
                if waveSepMetadata:
                    mod.add(SLShiftRightB32(sgpr(waveOffsetSgprIdx), 1, sgpr(waveOffsetSgprIdx), "wCompId = wId // 2"))
                if not kernel["ProblemType"]["MetadataLayout"]:
                    mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), round(mt // metaNumWaves), "woffset = wCompId * mt // metaNumWaves"))
                    mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), sgpr("SizeL"), f"woffset *= stride (SizeL / 8 for metadata)"))
                    mod.add(SLShiftRightB32(sgpr(waveOffsetSgprIdx), hex(3), sgpr(waveOffsetSgprIdx), "stride = SizeL / 2 (sparse) / 4 (bpe = 0.25)"))
                else:
                    mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), round(du * bpe // 2 // metaNumWaves), "woffset = wCompId * du * bpe / 2 (sparse) // metaNumWaves"))
                    mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), sgpr(sgprStrideName), f"woffset *= stride"))
            else:
                mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr("WaveIdx"), round(mt // numWaves * bpe // waveSplitDiv), f"woffset = wId * mt // numWaves * bpe // {waveSplitDiv}"))
                mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), tdmSeparateStride, f"woffset *= stride"))
            mod.add(SAddU32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx), sgpr(waveOffsetSgprIdx), "+= woffset"))
            mod.add(SAddCU32(sgpr(tmpSgprIdx+1), sgpr(tmpSgprIdx+1), 0, "+= woffset carry"))
            #add GSU offset
            if kernel["GlobalSplitU"] > 0 or kernel["GlobalSplitU"] == -1:
                gsuOffsetSgprIdx = waveOffsetSgprIdx
                mod.add(self.gsuIterOffset(writer, kernel, tc, gsuOffsetSgprIdx))
                if tp.get("isSwizzledTDM"):
                    # Swizzled tensor is contiguous in K at MI_dim*DepthU stride (matches the per-iter
                    # GlobalReadIncs); K-chunk start = gsuIterOffset * MI_dim*DepthU*bpe, no tlu/MXS scaling.
                    geom = tp["swzGeom"]
                    mod.add(SMulI32(sgpr(gsuOffsetSgprIdx), sgpr(gsuOffsetSgprIdx), geom.kIterBytes(), f"swizzle: gsuOffset = gsuIterOffset * MI({geom.mi})*DepthU({geom.depthU})*bpe({geom.bpe})"))
                else:
                    mod.add(SMulI32(sgpr(gsuOffsetSgprIdx), sgpr(gsuOffsetSgprIdx), gsuOffsetBytes, f"gsuOffset = gsuIterOffset * DepthU({depthU}) * bpe({bpe})"))
                    if "MXS" in tc:
                        mod.add(self.mulScaleKRowPitch(writer, kernel, tc, tIdx, gsuOffsetSgprIdx,
                                                       "MXS: scale GSU offset by the K-row pitch"))
                    elif tlu:
                        unrollStride = writer.strideRef(tc, unrollSummation[-1])
                        mod.add(SMulI32(sgpr(gsuOffsetSgprIdx), sgpr(gsuOffsetSgprIdx), unrollStride, "tlu=1, scale GSU offset by unroll stride"))
                mod.add(SAddU32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx), sgpr(gsuOffsetSgprIdx), "+= gsuOffset"))
                mod.add(SAddCU32(sgpr(tmpSgprIdx+1), sgpr(tmpSgprIdx+1), 0, "+= gsuOffset carry"))
            mod.add(SAddU32(sgpr(sgprAddr), sgpr(tmpSgprIdx), sgpr(sgprAddr), "+= baseAddr(lo)"))
            mod.add(SAddCU32(sgpr(f"{sgprAddr}+1"), sgpr(tmpSgprIdx+1), sgpr(f"{sgprAddr}+1"), "+= baseAddr(hi)"))
            if kernel["ProblemType"]["Batched"]:
                if kernel["ProblemType"]["StridedBatched"]:
                    batchIdx = sgpr("WorkGroup2")
                    if (kernel["ProblemType"]["SupportUserArgs"]
                        and tc in ("A", "B")):
                        writer.cmpNamedArgTypeEq(
                            mod, 3, "ArgType == 3 for General Batched GEMM")
                        mod.add(SCSelectB32(sgpr(waveOffsetSgprIdx), 0, batchIdx,
                                           "general batch uses an already-dereferenced matrix base"))
                        batchIdx = sgpr(waveOffsetSgprIdx)
                    batchStrideName = f"Stride{tc}{writer.states.indexChars[tp['ia'][2]]}"
                    batchBpe: float = 1 if tp["isM"] else bpe
                    mod.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx+1), sgpr(batchStrideName), batchIdx, comment="Batch: Stride*WG"))
                    with writer.allocTmpSgpr(1, tag="TensorDataMoverLoad_tmpSgprBpe") as bpeTmp:
                        mod.add(scalarMultiply64Bpe(tmpSgprIdx, tmpSgprIdx, batchBpe, bpeTmp.idx, comment="scale by bpe"))
                    mod.add(SAddU32(sgpr(sgprAddr), sgpr(tmpSgprIdx), sgpr(sgprAddr), "+= baseAddr(lo)"))
                    mod.add(SAddCU32(sgpr(f"{sgprAddr}+1"), sgpr(tmpSgprIdx+1), sgpr(f"{sgprAddr}+1"), "+= baseAddr(hi)"))
                else:
                    #TODO: support general batch
                    assert False, "Currently, TDM does not support general batch"
            #TODO: support stagger U
        return mod

    def calculateStartAddrWaveSeparated(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping, sgprAddr: int | str, dstGroup0: str = None, waveIdxSgpr: int | str = "WaveIdx") -> Module:
        """The start address for one member of a descriptor set, over its own wave share.

        `tdmWaveComponents` answers how many waves cooperate on this member and which right-shift
        of WaveIdx numbers them: the default row's two-member set takes `waveIdx >> 1` over
        `NumWaves // 2`, while a block row's uneven share can take WaveIdx itself or no shift at
        all.  `A_MX` gives A two waves and each scale one, because A is ~32x the bytes of a scale
        at MXBlock 32 and an equal split would leave half the waves nearly idle.
        """
        mod = Module()
        tc: str = tp["tensorChar"]
        tIdx: int = tp["idx"]
        bpe: float = tp["bpeGR"]
        tlu: int = tp["tlu"]
        assert bpe > 0, "bpe must > 0"
        tileStride: str | RegisterContainer = writer.strideRef(tc, tIdx)
        unrollSummation = [i for i in tp["ia"] if i in kernel["ProblemType"]["IndicesSummation"]]
        tdmSeparateStride: str | RegisterContainer = writer.strideRef(tc, unrollSummation[-1]) if tlu else writer.strideRef(tc, tIdx)
        sgprWorkgroupName: str = f"WorkGroup{tIdx}"
        vgprThreadIdName: str = "Serial"
        #TODO: temp hack
        numWaves: int = kernel["NumWaves"]
        assert numWaves > 1
        wavelen: int = kernel["WavefrontSize"]
        mt: int = kernel["MacroTile0"] if tc.endswith("A") else kernel["MacroTile1"]
        du: int = kernel["DepthU"]
        tile1Size: int = du if tlu else mt
        # See `calculateStartAddr`: the wave offset shrinks with the split only when the split
        # cuts dim1, i.e. when the geometry put the divisor there.
        _geo = writer.tdmSplitGeometry(kernel, tp)
        tdmSplit: int = _geo.factor
        waveSplitDiv: int = _geo.rowCountDivisor
        if tlu and ((kernel["ProblemType"]["Sparse"] == 1 and tp["isA"]) or (kernel["ProblemType"]["Sparse"] == 2 and tp["isB"])):
            tile1Size = tile1Size // 2
        if ("MXS" in tc):
            subTc = tc[3]
            mxUnit: int = kernel["MatrixInstK"] // kernel["ProblemType"][f"MXBlock{subTc}"]
        if "MXS" in tc:
            depthU: int = kernel["DepthU"] // kernel["ProblemType"][f"MXBlock{subTc}"]
        else:
            depthU: int = kernel["DepthU"]

        if (kernel["ProblemType"]["Sparse"] == 1 and tp["isA"]) or (kernel["ProblemType"]["Sparse"] == 2 and tp["isB"]) or tp["isM"]:
            depthU = depthU // 2

        gsuOffsetBytes: int = round(depthU * bpe)

        mod.addComment(f"TDM wave separated calc start addr of {tc}")

        with writer.allocTmpSgpr(3, tag="TensorDataMoverLoadWaveSeparated_tmpSgprRes") as tmpSgprRes:
            # numComp = how many waves cooperate on THIS member; the slice index runs 0..numComp-1.
            numComp, compShift, compOffset = tdmWaveComponents(kernel, tc)
            assert numComp >= 1, "numComp must be >= 1"
            tmpSgprIdx = tmpSgprRes.idx
            waveOffsetSgprIdx = tmpSgprRes.idx + 2
            mod.add(SMovB64(sgpr(tmpSgprIdx, 2), 0))
            if ("MXS" in tc):
                mxTile = mxFreeTile(kernel, tc)
                if mxTile > 1:
                    # (wg*MT)/MXBlockFree, not wg*ceil(MT/free): a 224-row tile
                    # starts at N=224 → scale row 1, not row 2.
                    mod.add(SMulI32(sgpr(tmpSgprIdx), sgpr(sgprWorkgroupName), round(mt * mxUnit * bpe), f"wgId * MT({mt}) * mxUnit({mxUnit}) * bpe({bpe})"))
                    mod.add(SLShiftRightB32(sgpr(tmpSgprIdx), hex(int(log2(mxTile))), sgpr(tmpSgprIdx), f"MXS 2D: (wg*MT)/MXBlockFree({mxTile})"))
                else:
                    mtScale = mxTdmTileM(mt, mxTile)
                    mod.add(SMulI32(sgpr(tmpSgprIdx), sgpr(sgprWorkgroupName), round(mxUnit * mtScale * bpe), f"wgId * mxUnit({mxUnit}) * (MT({mt})/MXBlockFree({mxTile})) * bpe({bpe})"))
            else:
                if tp.get("isSwizzledTDM"):
                    mod.add(self.swizzledTileStride(tp, tmpSgprIdx, mt, bpe))
                else:
                    mod.add(SMulI32(sgpr(tmpSgprIdx), tileStride, round(mt * bpe), f"tileStride * MT({mt}) * bpe({bpe})"))
                mod.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx+1), sgpr(tmpSgprIdx), sgpr(sgprWorkgroupName), comment="*= wgId"))
            #add wave offset
            if compShift is None:
                mod.add(SMovB32(sgpr(waveOffsetSgprIdx), 0, "wCompId = 0 (one wave carries this tensor)"))
            elif compOffset:
                mod.add(SSubU32(sgpr(waveOffsetSgprIdx), sgpr(waveIdxSgpr), compOffset, f"wCompId = WaveIdx - {compOffset}"))
                if compShift:
                    mod.add(SLShiftRightB32(sgpr(waveOffsetSgprIdx), compShift, sgpr(waveOffsetSgprIdx), f"wCompId >>= {compShift}"))
            elif compShift == 0:
                mod.add(SMovB32(sgpr(waveOffsetSgprIdx), sgpr(waveIdxSgpr), f"wCompId = WaveIdx = fTid // wavelen({wavelen})"))
            else:
                mod.add(SLShiftRightB32(sgpr(waveOffsetSgprIdx), compShift, sgpr(waveIdxSgpr), f"wCompId = WaveIdx >> {compShift}"))
            if ("MXS" in tc):
                mxDU = kernel["DepthU"] // kernel["ProblemType"][f"MXBlock{subTc}"]
                numMxKGroups = mxDU // mxUnit
                mxTile = mxFreeTile(kernel, tc)
                if numMxKGroups >= numComp and not mxSegmentSplit(kernel, tc):
                    # K-splitting: offset by stride to next k_group
                    scale = numMxKGroups // numComp
                    mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), (mxUnit * numMxKGroups // numComp), f"woffset = wCompId * mxUnit({mxUnit}) * numMxKGroups({numMxKGroups}) // numComp({numComp})"))
                    mod.add(self.mulScaleKRowPitch(writer, kernel, tc, tIdx, waveOffsetSgprIdx,
                                                   "woffset *= K-row pitch"))
                else:
                    # M/N-splitting: offset within same k_group along tile dimension.
                    # 0 when scale-rows < numComp: all comps share the WG start
                    # (extra comps are 0-wide via dim0).
                    mSplit = mxTdmMSplitStride(mt, mxTile, numComp)
                    mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), round(mSplit * mxUnit * bpe), f"woffset = wCompId * mSplit({mSplit}) * mxUnit({mxUnit}) * bpe({bpe})"))
            elif tp.get("isSwizzledTDM"):
                # Swizzled-B: host buffer is nO-major with row stride0 = MI_N*paddedK (elements),
                # paddedK = roundup(SizeL, padK). Component wCompId loads rowsPerComp nO rows ->
                # woffset = wCompId * rowsPerComp * MI_N * paddedK * bpe.
                geom        = tp["swzGeom"]                 # SwizzledTdmGeometry.compGlobalOffsetBytes
                swzMiN      = geom.mi
                padK        = geom.padK
                rowsPerComp, swzReplicate = geom.compRows(numComp)
                if swzReplicate:
                    rowsPerComp = 0  # every component loads the whole tile from the WG base
                with writer.allocTmpSgpr(1, tag="swzWSglobal") as swzTmp:
                    pk = swzTmp.idx
                    mod.add(SAddU32(sgpr(pk), sgpr("SizeL"), padK - 1, "paddedK = SizeL + padK-1"))
                    mod.add(SAndB32(sgpr(pk), sgpr(pk), hex(0xFFFFFFFF & ~(padK - 1)), "paddedK &= ~(padK-1)"))
                    mod.add(SMulI32(sgpr(pk), sgpr(pk), round(swzMiN * rowsPerComp * bpe), f"stride0*rowsPerComp*bpe = MI_N*paddedK*{rowsPerComp}*{bpe}"))
                    mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), sgpr(pk), "woffset = wCompId * rowsPerComp * MI_N*paddedK*bpe"))
            else:
                mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), round(tile1Size // numComp * bpe // waveSplitDiv), f"woffset = wCompId * tile1({tile1Size}) // numComp({numComp}) * bpe({bpe}) // {waveSplitDiv}"))
                mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), tdmSeparateStride, f"woffset *= tdmSeparateStride"))
            mod.add(SAddU32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx), sgpr(waveOffsetSgprIdx), "+= woffset"))
            mod.add(SAddCU32(sgpr(tmpSgprIdx+1), sgpr(tmpSgprIdx+1), 0, "+= woffset carry"))
            #add GSU offset
            if kernel["GlobalSplitU"] > 0 or kernel["GlobalSplitU"] == -1:
                gsuOffsetSgprIdx = waveOffsetSgprIdx
                mod.add(self.gsuIterOffset(writer, kernel, tc, gsuOffsetSgprIdx))
                if tp.get("isSwizzledTDM"):
                    # Swizzled tensor is contiguous in K at MI_dim*DepthU stride (matches the per-iter
                    # GlobalReadIncs); K-chunk start = gsuIterOffset * MI_dim*DepthU*bpe, no tlu/MXS scaling.
                    geom = tp["swzGeom"]
                    mod.add(SMulI32(sgpr(gsuOffsetSgprIdx), sgpr(gsuOffsetSgprIdx), geom.kIterBytes(), f"swizzle: gsuOffset = gsuIterOffset * MI({geom.mi})*DepthU({geom.depthU})*bpe({geom.bpe})"))
                else:
                    mod.add(SMulI32(sgpr(gsuOffsetSgprIdx), sgpr(gsuOffsetSgprIdx), gsuOffsetBytes, f"gsuOffset = gsuIterOffset * DepthU({depthU}) * bpe({bpe})"))
                    if "MXS" in tc:
                        mod.add(self.mulScaleKRowPitch(writer, kernel, tc, tIdx, gsuOffsetSgprIdx,
                                                       "MXS: scale GSU offset by the K-row pitch"))
                    elif tlu:
                        unrollStride = writer.strideRef(tc, unrollSummation[-1])
                        mod.add(SMulI32(sgpr(gsuOffsetSgprIdx), sgpr(gsuOffsetSgprIdx), unrollStride, "tlu=1, scale GSU offset by unroll stride"))
                mod.add(SAddU32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx), sgpr(gsuOffsetSgprIdx), "+= gsuOffset"))
                mod.add(SAddCU32(sgpr(tmpSgprIdx+1), sgpr(tmpSgprIdx+1), 0, "+= gsuOffset carry"))
            if dstGroup0 is not None:
                mod.add(SAddU32(sgpr(f"{dstGroup0}+2"), sgpr(f"{dstGroup0}+2"), sgpr(tmpSgprIdx), "+= tileOffset(lo)"))
                mod.add(SAddCU32(sgpr(f"{dstGroup0}+3"), sgpr(f"{dstGroup0}+3"), sgpr(tmpSgprIdx+1), "+= tileOffset(hi)"))
            else:
                mod.add(SAddU32(sgpr(sgprAddr), sgpr(tmpSgprIdx), sgpr(sgprAddr), "+= baseAddr(lo)"))
                mod.add(SAddCU32(sgpr(f"{sgprAddr}+1"), sgpr(tmpSgprIdx+1), sgpr(f"{sgprAddr}+1"), "+= baseAddr(hi)"))

            if kernel["ProblemType"]["Batched"]:
                if kernel["ProblemType"]["StridedBatched"]:
                    batchIdx = sgpr("WorkGroup2")
                    if (kernel["ProblemType"]["SupportUserArgs"]
                        and tc in ("A", "B")):
                        writer.cmpNamedArgTypeEq(
                            mod, 3, "ArgType == 3 for General Batched GEMM")
                        mod.add(SCSelectB32(sgpr(waveOffsetSgprIdx), 0, batchIdx,
                                           "general batch uses an already-dereferenced matrix base"))
                        batchIdx = sgpr(waveOffsetSgprIdx)
                    batchStrideName = f"Stride{tc}{writer.states.indexChars[tp['ia'][2]]}"
                    batchBpe: float = 1 if tp["isM"] else bpe
                    mod.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(tmpSgprIdx), sgpr(tmpSgprIdx+1), sgpr(batchStrideName), batchIdx, comment="Batch: Stride*WG"))
                    with writer.allocTmpSgpr(1, tag="TensorDataMoverLoadWaveSeparated_tmpSgprBpe") as bpeTmp:
                        mod.add(scalarMultiply64Bpe(tmpSgprIdx, tmpSgprIdx, batchBpe, bpeTmp.idx, comment="scale by bpe"))
                    if dstGroup0 is not None:
                        # For wave-separated path: descriptor was set from base AddressA before this runs.
                        # Add batch offset directly to descriptor to match where tile offset goes.
                        mod.add(SAddU32(sgpr(f"{dstGroup0}+2"), sgpr(f"{dstGroup0}+2"), sgpr(tmpSgprIdx), "+= batchOffset(lo)"))
                        mod.add(SAddCU32(sgpr(f"{dstGroup0}+3"), sgpr(f"{dstGroup0}+3"), sgpr(tmpSgprIdx+1), "+= batchOffset(hi)"))
                    else:
                        mod.add(SAddU32(sgpr(sgprAddr), sgpr(tmpSgprIdx), sgpr(sgprAddr), "+= baseAddr(lo)"))
                        mod.add(SAddCU32(sgpr(f"{sgprAddr}+1"), sgpr(tmpSgprIdx+1), sgpr(f"{sgprAddr}+1"), "+= baseAddr(hi)"))
                else:
                    #TODO: support general batch
                    assert False, "Currently, TDM does not support general batch"
            #TODO: support stagger U
        return mod

    def issueLoad(self, group0: int | str, group1: int | str, group2: Optional[int | str], group3: Optional[int | str],
                  tensor: Optional[TENSORModifiers] = None) -> Module:
        mod = Module("tensor load")
        if len(self.mem_token) > 1:
            comment = f"sync LDS {self.mem_token}"
        elif len(self.mem_token) == 1:
            comment = f"sync LDS%u"%(self.mem_token[0])
        else:
            comment = "No MemToken for TDM load"
        if all(g is not None for g in [group2, group3]):
            tensorLoadToLds = TensorLoadToLds(sgpr(group0, self.GROUP0_NUM_SGPR), sgpr(group1, self.GROUP1_NUM_SGPR),\
                                              sgpr(group2, self.GROUP2_NUM_SGPR), sgpr(group3, self.GROUP3_NUM_SGPR), comment=comment,
                                              tensor=tensor)
        else:
            tensorLoadToLds = TensorLoadToLds(sgpr(group0, self.GROUP0_NUM_SGPR), sgpr(group1, self.GROUP1_NUM_SGPR),\
                                              None, None, comment=comment, tensor=tensor)

        if self.mem_token is not None:
            tensorLoadToLds.setMemToken(MemTokenData(self.mem_token))

        # logical-IR migration (Phase 3 Slice: global-read): the TDM
        # tensor_load_to_lds IS the gfx1250 global-read instruction. Lower it to a
        # LogicalLeaf (trial-gated) so global read joins local read/write on
        # logical IR. The mem token set above is captured by the eager lowering.
        # The in-path _splitTdmLoad pass routes it via sched_is_tensor_load_to_lds
        # (the seam, leaf-aware), not getParams(), so it keeps working. The C++
        # converter's prefetch-region grouping (itemContainsPrefetchLoad) is also
        # leaf-aware so the loopWithPrefetch boundary -- hence software-pipeline
        # placement -- is unchanged. Tight region keeps the blast radius to
        # exactly this instruction.
        with logical_region("globalReadTdmLoad"):
            tensorLoadToLds = maybe_logical_leaf(tensorLoadToLds)

        mod.add(tensorLoadToLds)
        return mod

    def initOperands(self, group0: int | str, group1: int | str, group2: Optional[int | str], group3: Optional[int | str]) -> Module:
        mod = Module("tdmInit")
        for i in range(self.GROUP0_NUM_SGPR):
            val = 1 if i == 0 else 0
            mod.add(SMovB32(sgpr(f"{group0}+{i}"), val))

        mod.add(SOrB32(sgpr(f"{group0}+3"), sgpr(f"{group0}+3"), hex(2 << 30), "set type field to 2(image)"))

        for i in range(self.GROUP1_NUM_SGPR):
            mod.add(SMovB32(sgpr(f"{group1}+{i}"), 0))

        if group2 is not None:
            for i in range(self.GROUP2_NUM_SGPR):
                mod.add(SMovB32(sgpr(f"{group2}+{i}"), 0))

        if group3 is not None:
            for i in range(self.GROUP3_NUM_SGPR):
                mod.add(SMovB32(sgpr(f"{group3}+{i}"), 0))

        return mod

    @staticmethod
    def dataSizeShift(dtype: DataType, isMetadata: bool = False) -> int:
        # TDM data_size is log2(element bytes), max 3 (8B).
        numBytes = dtype.numBytes()
        if isMetadata or numBytes <= 1:
            return 0
        if numBytes <= 8:
            return int(log2(numBytes))
        raise AssertionError(f"unsupported dtype for TDM data_size: {dtype}")

    def setDataType(self, dtype: DataType, group1: str | int, isMetadata: bool = False) -> Module:
        mod = Module()
        dataSizeOp = self.dataSizeShift(dtype, isMetadata)
        mod.add(SAndB32(sgpr(group1), sgpr(group1), hex(0xFFFCFFFF), "Reset data_size"))
        mod.add(SOrB32(sgpr(group1), sgpr(group1), hex(dataSizeOp << 16), f"Set data_size to {dataSizeOp}"))
        return mod

    def setLdsAddr(self, group0: int | str, ldsAddr: int | RegisterContainer) -> Module:
        mod = Module()
        mod.addComment("TDM set LDS addr")
        mod.add(SMovB32(sgpr(f"{group0}+1"), ldsAddr))
        return mod

    def getLdsAddrSgprName(self, group0: int | str) -> str:
        return f"{group0}+1"

    def setPadding(self, group1: int | str, ldsBlockSizePerPad: int, ldsPadSize: int) -> Module:
        mod = Module()
        if ldsBlockSizePerPad != 0 and ldsPadSize != 0:
          mod.addComment("TDM set padding")
          pad_interval = self.calPadInterval(ldsBlockSizePerPad)
          pad_amount = self.calPadAmount(ldsPadSize)
          value = hex((1 << 20) | (pad_interval << 22) | (pad_amount << 25))
          mod.add(SOrB32(sgpr(f"{group1}+0"), sgpr(f"{group1}+0"), value, f"set padding {ldsPadSize} per block {ldsBlockSizePerPad}"))
        return mod

    def setGlobalAddr(self, group0: int | str, sgprGlobalAddr: int | str) -> Module:
        mod = Module()
        mod.addComment("TDM set global addr")
        mod.add(SMovB64(sgpr(f"{group0}+2", 2), sgpr(sgprGlobalAddr, 2)))
        mod.add(SOrB32(sgpr(f"{group0}+3"), sgpr(f"{group0}+3"), hex(2 << 30), "set type field to 2(image)"))
        return mod

    def incrementGlobalAddr(self, writer: "KernelWriterAssembly", group0: int | str, sgprIncrement: int | str) -> Module:
        mod = Module()
        mod.addComment("TDM increment global addr")
        # Persistent, unstaggered non-transposed tensors can fold their
        # increment into an assembler constant instead of reserving an SGPR.
        # Paired-wave TDM increments still live in their own descriptor SGPR.
        if isinstance(sgprIncrement, str) and sgprIncrement.startswith("GlobalReadIncs"):
            tc = sgprIncrement[len("GlobalReadIncs"):]
            increment = writer.globalReadIncsOperand(tc, 0)
        else:
            increment = sgpr(sgprIncrement)
        mod.add(SAddU32(sgpr(f"{group0}+2"), sgpr(f"{group0}+2"), increment, "TDM increment lo"))
        mod.add(SAddCU32(sgpr(f"{group0}+3"), sgpr(f"{group0}+3"), 0, "TDM increment hi (carry)"))
        return mod

    def setIterationEnabled(self, group1, enabled: bool) -> Module:
        mod = Module()
        if enabled:
            mod.add(SOrB32(sgpr(group1), sgpr(group1), hex(1 << 19),
                           "set iterate_enable (D# Group 1 bit 19)"))
        else:
            mod.add(SAndB32(sgpr(group1), sgpr(group1), hex(0xFFF7FFFF),
                            "clear iterate_enable (D# Group 1 bit 19)"))
        return mod

    def resetTensorDimForTail(self, group1: int | str, sgprTail: int, tdmDescIdx: int, writer: "KernelWriterAssembly", constShifter: int=0, isMXS: bool=False, isSparseTrack: bool=False, isMetadata: bool=False) -> Module:
        mod = Module()
        mod.addComment("TDM reset tensor dim for tail")

        def descSgprName(idx: int) -> str:
          assert idx < 4
          return f"{group1}+{idx}"

        # Clear the previous data for L
        mod.add(SAndB32(sgpr(descSgprName(tdmDescIdx)), sgpr(descSgprName(tdmDescIdx)), hex(0x0000FFFF)))
        mod.add(SAndB32(sgpr(descSgprName(tdmDescIdx+1)), sgpr(descSgprName(tdmDescIdx+1)), hex(0xFFFF0000)))

        with writer.allocTmpSgpr(1, tag="resetTensorDimForTail_tmpSgpr") as tmpSgpr:
            if isMXS:
                tmp = (1 << constShifter) - 1
                mod.add(SAddU32(sgpr(tmpSgpr.idx), sgpr(sgprTail), tmp))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(tmpSgpr.idx)))
                mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(descSgprName(tdmDescIdx)), sgpr(descSgprName(tdmDescIdx)), sgpr(tmpSgpr.idx)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprTail)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(descSgprName(tdmDescIdx+1)), sgpr(descSgprName(tdmDescIdx+1)), sgpr(tmpSgpr.idx)))
            elif isSparseTrack or isMetadata:
                # sparse A/B: tensor_dim0 must be K/2 (compressed), divide SizeL by 2.
                # Metadata additionally packs 4 elements/byte (bpe=0.25), so divide by 4
                # more (mirrors setTensorDim0's isMetadata handling).
                mod.add(SMovB32(sgpr(tmpSgpr.idx), sgpr(sgprTail)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(1), sgpr(tmpSgpr.idx), "sizeL /= 2 for sparse matrix"))
                if isMetadata:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(2), sgpr(tmpSgpr.idx), "sizeL /= 4 for metadata (bpe = 0.25)"))
                mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(descSgprName(tdmDescIdx)), sgpr(descSgprName(tdmDescIdx)), sgpr(tmpSgpr.idx)))
                mod.add(SMovB32(sgpr(tmpSgpr.idx), sgpr(sgprTail)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(1), sgpr(tmpSgpr.idx), "sizeL /= 2 for sparse matrix"))
                if isMetadata:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(2), sgpr(tmpSgpr.idx), "sizeL /= 4 for metadata (bpe = 0.25)"))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(descSgprName(tdmDescIdx+1)), sgpr(descSgprName(tdmDescIdx+1)), sgpr(tmpSgpr.idx)))
            else:
              if constShifter:
                  mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprTail)))
                  mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
              else:
                  mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(sgprTail)))
              mod.add(SOrB32(sgpr(descSgprName(tdmDescIdx)), sgpr(descSgprName(tdmDescIdx)), sgpr(tmpSgpr.idx)))

              if constShifter:
                  mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprTail)))
                  mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
              else:
                  mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(sgprTail)))
              mod.add(SOrB32(sgpr(descSgprName(tdmDescIdx+1)), sgpr(descSgprName(tdmDescIdx+1)), sgpr(tmpSgpr.idx)))

        return mod

    def setTensorDim0(self, group1: int | str, sgprDim0: int | str, writer: "KernelWriterAssembly", constShifter: int=0, isMXS: bool=False, isSparseTrack: int=0, isMetadata: bool=False) -> Module:
        mod = Module()
        mod.addComment("TDM set tensor dim 0")
        mod.add(SAndB32(sgpr(f"{group1}+1"), sgpr(f"{group1}+1"), hex(0x0000FFFF)))
        mod.add(SAndB32(sgpr(f"{group1}+2"), sgpr(f"{group1}+2"), hex(0xFFFF0000)))

        with writer.allocTmpSgpr(1, tag="setTensorDim0_tmpSgpr") as tmpSgpr:
            if isMXS:
                mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprDim0)))
                mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(f"{group1}+1"), sgpr(f"{group1}+1"), sgpr(tmpSgpr.idx)))
                mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprDim0)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(f"{group1}+2"), sgpr(f"{group1}+2"), sgpr(tmpSgpr.idx)))
            elif isSparseTrack or isMetadata:
                # lo 16 bits
                mod.add(SMovB32(sgpr(tmpSgpr.idx), sgpr(sgprDim0)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(1), sgpr(tmpSgpr.idx), "sizeL /= 2 for sparse matrix"))
                if isMetadata:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(2), sgpr(tmpSgpr.idx), "sizeL /= 4 for metadata (bpe = 0.25)"))
                if constShifter:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(tmpSgpr.idx)))
                mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(f"{group1}+1"), sgpr(f"{group1}+1"), sgpr(tmpSgpr.idx)))
                # hi 16 bits
                mod.add(SMovB32(sgpr(tmpSgpr.idx), sgpr(sgprDim0)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(1), sgpr(tmpSgpr.idx), "sizeL /= 2 for sparse matrix"))
                if isMetadata:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(2), sgpr(tmpSgpr.idx), "sizeL /= 4 for metadata (bpe = 0.25)"))
                if constShifter:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(tmpSgpr.idx)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(f"{group1}+2"), sgpr(f"{group1}+2"), sgpr(tmpSgpr.idx)))
            else:
                if constShifter:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprDim0)))
                    mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                else:
                    mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(sgprDim0)))
                mod.add(SOrB32(sgpr(f"{group1}+1"), sgpr(f"{group1}+1"), sgpr(tmpSgpr.idx)))
                if constShifter:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprDim0)))
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                else:
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(sgprDim0)))
                mod.add(SOrB32(sgpr(f"{group1}+2"), sgpr(f"{group1}+2"), sgpr(tmpSgpr.idx)))

        return mod

    def setTensorDim1(self, group1: int | str, sgprDim1: int | str, writer: "KernelWriterAssembly", constShifter: int=0, isMXS: bool=False, isSparseTrack: int=0, isMetadata: bool=False) -> Module:
        mod = Module()
        mod.addComment("TDM set tensor dim 1")
        mod.add(SAndB32(sgpr(f"{group1}+2"), sgpr(f"{group1}+2"), hex(0x0000FFFF)))
        mod.add(SAndB32(sgpr(f"{group1}+3"), sgpr(f"{group1}+3"), hex(0xFFFF0000)))
        with writer.allocTmpSgpr(1, tag="setTensorDim1_tmpSgpr") as tmpSgpr:
            if isMXS:
                tmp = (1 << constShifter) - 1
                mod.add(SAddU32(sgpr(tmpSgpr.idx), sgpr(sgprDim1), tmp))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(tmpSgpr.idx)))
                mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(f"{group1}+2"), sgpr(f"{group1}+2"), sgpr(tmpSgpr.idx)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprDim1)))
                mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                mod.add(SOrB32(sgpr(f"{group1}+3"), sgpr(f"{group1}+3"), sgpr(tmpSgpr.idx)))
            else:
                if isSparseTrack or isMetadata:
                    # lo 16 bits
                    mod.add(SMovB32(sgpr(tmpSgpr.idx), sgpr(sgprDim1)))
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(1), sgpr(tmpSgpr.idx), "sizeL /= 2 for sparse matrix"))
                    if isMetadata:
                        mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(2), sgpr(tmpSgpr.idx), "sizeL /= 4 for metadata (bpe = 0.25)"))
                    if constShifter:
                        mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(tmpSgpr.idx)))
                    mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                    mod.add(SOrB32(sgpr(f"{group1}+2"), sgpr(f"{group1}+2"), sgpr(tmpSgpr.idx)))
                    # hi 16 bits
                    mod.add(SMovB32(sgpr(tmpSgpr.idx), sgpr(sgprDim1)))
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(1), sgpr(tmpSgpr.idx), "sizeL /= 2 for sparse matrix"))
                    if isMetadata:
                        mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(2), sgpr(tmpSgpr.idx), "sizeL /= 4 for metadata (bpe = 0.25)"))
                    if constShifter:
                        mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(tmpSgpr.idx)))
                    mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                    mod.add(SOrB32(sgpr(f"{group1}+3"), sgpr(f"{group1}+3"), sgpr(tmpSgpr.idx)))
                else:
                    if constShifter:
                        mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprDim1)))
                        mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                    else:
                        mod.add(SLShiftLeftB32(sgpr(tmpSgpr.idx), hex(16), sgpr(sgprDim1)))
                    mod.add(SOrB32(sgpr(f"{group1}+2"), sgpr(f"{group1}+2"), sgpr(tmpSgpr.idx)))
        
                    if constShifter:
                        mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(constShifter), sgpr(sgprDim1)))
                        mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(tmpSgpr.idx)))
                    else:
                        mod.add(SLShiftRightB32(sgpr(tmpSgpr.idx), hex(16), sgpr(sgprDim1)))
                    mod.add(SOrB32(sgpr(f"{group1}+3"), sgpr(f"{group1}+3"), sgpr(tmpSgpr.idx)))

        return mod

    def setTensorTile0(self, group1: int | str, tile0: int, writer: "KernelWriterAssembly", constShifter: int=0) -> Module:
        mod = Module()
        mod.addComment("TDM set tensor tile 0")
        mod.add(SAndB32(sgpr(f"{group1}+3"), sgpr(f"{group1}+3"), hex(0x0000FFFF)))
        mod.add(SOrB32(sgpr(f"{group1}+3"), sgpr(f"{group1}+3"), hex(((tile0 >> constShifter) & 0xFFFF) << 16), f"set tile0 to {tile0 >> constShifter}"))
        return mod

    def setTensorTile1(self, group1: int | str, tile1, writer: "KernelWriterAssembly", constShifter: int=0) -> Module:
        mod = Module()
        mod.addComment("TDM set tensor tile 1")
        mod.add(SAndB32(sgpr(f"{group1}+4"), sgpr(f"{group1}+4"), hex(0xFFFF0000)))
        mod.add(SOrB32(sgpr(f"{group1}+4"), sgpr(f"{group1}+4"), hex((tile1 >> constShifter) & 0xFFFF), f"set tile1 to {tile1 >> constShifter}"))
        return mod

    def setTensorStride0(self, group1: int | str, sgprStride0: int | str | RegisterContainer, constShifter: int=0, isMXS: bool=False) -> Module:
        mod = Module()
        if isMXS:
            mod.add(SLShiftLeftB32(sgpr(f"{group1}+5"), hex(constShifter), sgpr(sgprStride0)))
        elif constShifter:
            if isinstance(sgprStride0, RegisterContainer):
                mod.add(SLShiftRightB32(sgpr(f"{group1}+5"), hex(constShifter), sgprStride0))
            else:
                mod.add(SLShiftRightB32(sgpr(f"{group1}+5"), hex(constShifter), sgpr(sgprStride0)))
        else:
            if isinstance(sgprStride0, RegisterContainer):
                mod.add(SMovB32(sgpr(f"{group1}+5"), sgprStride0))
            else:
                mod.add(SMovB32(sgpr(f"{group1}+5"), sgpr(sgprStride0)))
        #TODO: support 48-bit stride
        mod.add(SMovB32(sgpr(f"{group1}+6"), 0))
        return mod

    def setTensorStride0Metadata(self, group1: int | str, sgprMetadataStride0I: str) -> Module:
        mod = Module()
        mod.add(SMovB32(sgpr(f"{group1}+5"), sgpr(sgprMetadataStride0I))) # Currently use SizeL for metadata
        mod.add(SLShiftRightB32(sgpr(f"{group1}+5"), hex(3), sgpr(f"{group1}+5"), "stride = SizeL / 2 (sparse) / 4 (bpe = 0.25)"))
        mod.add(SMovB32(sgpr(f"{group1}+6"), 0))
        return mod

    def setMulticastMask(self, group1: int | str, mask: str, writer: "KernelWriterAssembly") -> Module:
        mod = Module()
        mod.add(SOrB32(sgpr(f"{group1}"), sgpr(f"{group1}"), sgpr(f"{mask}")))
        return mod

    def setIterationIncrements(self, group2: int | str, ldsInc: int, sgprGlobalInc: int | str) -> Module:
        mod = Module()
        mod.add(SMovB32(sgpr(f"{group2}+1"), hex(ldsInc), f"set lds increment to {ldsInc}"))
        mod.add(SMovB32(sgpr(f"{group2}+2"), sgpr(sgprGlobalInc)))
        #TODO: skip high 16-bit
        return mod

    def setIterations(self, group2: int | str, sgprNumIters: int | str) -> Module:
        mod = Module()
        mod.add(SMovB32(sgpr(f"{group2}+3"), sgpr(sgprNumIters)))
        mod.add(SLShiftLeftB32(sgpr(f"{group2}+3"), hex(16), sgpr(f"{group2}+3")))
        return mod

    @staticmethod
    def calPadInterval(ldsBlockSizePerPad: int) -> int:
        ldsBlockDwordsPerPad = ldsBlockSizePerPad // 4 # bytes to dwords
        assert ldsBlockDwordsPerPad > 0
        assert (ldsBlockDwordsPerPad & (ldsBlockDwordsPerPad - 1)) == 0, \
            f"LdsBlockSizePerPad//4 ({ldsBlockDwordsPerPad}) must be a power of 2 for TDM hardware encoding"
        return int(log2(ldsBlockDwordsPerPad)) - 1

    @staticmethod
    def calPadAmount(ldsPadSize: int) -> int:
        ldsPadDwords =  ldsPadSize // 4 # bytes to dwords
        assert ldsPadDwords > 0
        return ldsPadDwords - 1


class TensorDataMoverStore:
    """Descriptor builder for tensor_store_from_lds (LDS -> global) and tensor_load_to_lds, two-group form.

    Not a Component: TensorDataMoverLoad already matches TDMInst/HasTDM, and a second match would
    make Component.find() raise. The descriptor layout is the one tensor_load_to_lds uses; for the
    tile of D or C, tile_dim0 = the pitch of the staged tile, MacroTile0 + _TDMStoreLdsPad (contiguous), tile_dim1 =
    the columns of one wave and tensor_dim0_stride = StrideD or StrideC, with tile_dim0 and the stride in data_size
    units: elements, except complex double, whose element is two 8-byte units.
    A store drops the elements outside tensor_dim0/tensor_dim1 and a load writes zeros for them, which is what clamps
    an edge tile and keeps the pad rows of _TDMStoreLdsPad out of D.
    mem_token is the LDS memory token of the tile the instruction reads or writes.
    """
    GROUP0_NUM_SGPR = 4
    GROUP1_NUM_SGPR = 8

    def __init__(self, mem_token: list[int]):
        self.mem_token = mem_token

    @staticmethod
    def _sg(base: int | str, off: int = 0):
        # allocTmpSgpr yields int indices -> numeric arithmetic; defined-symbol names -> "name+off".
        if isinstance(base, int):
            return sgpr(base + off)
        return sgpr(base if off == 0 else f"{base}+{off}")

    def initOperands(self, group0: int | str, group1: int | str) -> Module:
        # The caller writes group0+1..3, type field included, and setTensorStride0 writes group1+5..6, so only the
        # other words are cleared. Each setter below ORs its field into a word that holds no other bits there yet.
        mod = Module("tdmInit")
        mod.add(SMovB32(self._sg(group0, 0), 1))  # group0[0] bit0 = count = 1
        for i in (0, 1, 2, 3, 4, 7):
            mod.add(SMovB32(self._sg(group1, i), 0))
        return mod

    def setDataSize(self, numBytes: int, group1: str | int) -> Module:
        mod = Module()
        assert numBytes in (1, 2, 4, 8), f"unsupported element size for TDM data_size: {numBytes}"
        dataSizeOp = int(log2(numBytes))
        if dataSizeOp:
            mod.add(SOrB32(self._sg(group1), self._sg(group1), hex(dataSizeOp << 16), f"Set data_size to {dataSizeOp}"))
        return mod

    def setTensorDim0(self, group1: int | str, sgprDim0: int | str, sgprTmp: int) -> Module:
        # tensor_dim0 bit176: group1+1 hi16 + group1+2 lo16; sgprTmp is overwritten
        mod = Module()
        mod.addComment("TDM set tensor dim 0")
        mod.add(SLShiftLeftB32(sgpr(sgprTmp), hex(16), sgpr(sgprDim0)))
        mod.add(SOrB32(self._sg(group1, 1), self._sg(group1, 1), sgpr(sgprTmp)))
        mod.add(SLShiftRightB32(sgpr(sgprTmp), hex(16), sgpr(sgprDim0)))
        mod.add(SOrB32(self._sg(group1, 2), self._sg(group1, 2), sgpr(sgprTmp)))
        return mod

    def setTensorDim1(self, group1: int | str, sgprDim1: int | str, sgprTmp: int) -> Module:
        # tensor_dim1 bit208: group1+2 hi16 + group1+3 lo16; sgprTmp is overwritten
        mod = Module()
        mod.addComment("TDM set tensor dim 1")
        mod.add(SLShiftLeftB32(sgpr(sgprTmp), hex(16), sgpr(sgprDim1)))
        mod.add(SOrB32(self._sg(group1, 2), self._sg(group1, 2), sgpr(sgprTmp)))
        mod.add(SLShiftRightB32(sgpr(sgprTmp), hex(16), sgpr(sgprDim1)))
        mod.add(SOrB32(self._sg(group1, 3), self._sg(group1, 3), sgpr(sgprTmp)))
        return mod

    def setTensorTile0(self, group1: int | str, tile0: int) -> Module:
        # tile_dim0 bit240: group1+3 hi16 (immediate); 0 makes the transfer a NOP
        assert 0 < tile0 <= 0xFFFF, f"tile_dim0 {tile0} is outside 1..0xFFFF"
        mod = Module()
        mod.addComment("TDM set tensor tile 0")
        mod.add(SOrB32(self._sg(group1, 3), self._sg(group1, 3), hex(tile0 << 16), f"set tile0 to {tile0}"))
        return mod

    def setTensorTile1(self, group1: int | str, tile1: int) -> Module:
        # tile_dim1 bit256: group1+4 lo16 (immediate), 1 to 0xFFFF.
        assert 0 < tile1 <= 0xFFFF, f"tile_dim1 {tile1} is outside 1..0xFFFF"
        mod = Module()
        mod.addComment("TDM set tensor tile 1")
        mod.add(SOrB32(self._sg(group1, 4), self._sg(group1, 4), hex(tile1), f"set tile1 to {tile1}"))
        return mod

    def setTensorStride0(self, group1: int | str, sgprStride0: int | str | RegisterContainer, units: int = 1) -> Module:
        # tensor_dim0_stride bit288: 48 bits, group1+5 and the low half of group1+6, whose high half is tensor_dim1_stride
        # (unused in the two-group form). sgprStride0 holds a 32-bit stride in elements; an element is `units`
        # data_size units. group1+5 is odd and 64-bit SGPR operands must be even-aligned, so a doubled stride is
        # added with carry.
        mod = Module()
        mod.addComment("TDM set tensor stride 0")
        stride = sgprStride0 if isinstance(sgprStride0, RegisterContainer) else sgpr(sgprStride0)
        if units == 1:
            mod.add(SMovB32(self._sg(group1, 5), stride))
            mod.add(SMovB32(self._sg(group1, 6), 0))
        else:
            assert units == 2, f"unsupported data_size units per element: {units}"
            mod.add(SAddU32(dst=self._sg(group1, 5), src0=stride, src1=stride, comment="stride in data_size units"))
            mod.add(SAddCU32(dst=self._sg(group1, 6), src0=0, src1=0, comment="bit 32 of the stride"))
        return mod

    def _syncComment(self) -> str:
        return "sync LDS%u" % self.mem_token[0] if len(self.mem_token) == 1 else f"sync LDS {self.mem_token}"

    def issueStore(self, group0: int | str, group1: int | str,
                   tensor: Optional[TENSORModifiers] = None) -> Module:
        mod = Module("tensor store")
        tensorStore = TensorStoreFromLds(sgpr(group0, self.GROUP0_NUM_SGPR), sgpr(group1, self.GROUP1_NUM_SGPR),
                                         None, None, comment=self._syncComment(), tensor=tensor)
        tensorStore.setMemToken(MemTokenData(self.mem_token))
        mod.add(tensorStore)
        return mod

    def issueLoad(self, group0: int | str, group1: int | str,
                  tensor: Optional[TENSORModifiers] = None) -> Module:
        mod = Module("tensor load")
        tensorLoad = TensorLoadToLds(sgpr(group0, self.GROUP0_NUM_SGPR), sgpr(group1, self.GROUP1_NUM_SGPR),
                                     None, None, comment=self._syncComment(), tensor=tensor)
        tensorLoad.setMemToken(MemTokenData(self.mem_token))
        mod.add(tensorLoad)
        return mod
