from ..Component import GL2Prefetch
from ..Common import INDEX_CHARS
from typing import Mapping, Optional
from rocisa.code import Module, Label
from rocisa.instruction import SMulI32, SAddU64, VMovB32, VAddU32, VAddCOU32, \
    VAddCCOU32, VAddNCU64, VLShiftRightB32, VMulLOU32, VMulHIU32, GlobalPrefetchB8, \
    VCmpGtU32, VCndMaskB32, SSubI32, SMovB32, SMovB64, SAddU32, SAddCU32, SAndB32, SBranch, \
    SCBranchSCC0, SCBranchSCC1, SCMovB32, SCMovB64, SCmpEQU32, SLShiftRightB32, SLoadB64, \
    SMulHIU32, SWaitCnt, SSubU32, SMaxI32, SLShiftLeftB32, SAddI32, SBfeU32, SCmpGeU32, SCmpGtU32, \
    SCSelectB32, SLShiftRightB64, SOrB32, VLShiftRightB64, VSubU32
from rocisa.container import sgpr, vgpr, RegisterContainer, VCC, EXEC, GLOBALModifiers, ContinuousRegister
from rocisa.functions import vectorMultiply64Bpe, vectorMultiplyBpe, scalarMultiplyBpe, \
    scalarMultiply64Bpe, vectorStaticDivideAndRemainder, scalarStaticRemainder
from rocisa.enum import TemporalHint, CacheScope
from math import log2, ceil
from ..Common.MxScaleLayout import mxFreeTile, mxGl2CoalescedDim
from ..Common.Utilities import SWIZZLE_BLOCK_ROWS
from ..ExecutionPolicy import isPersistent, isRuntimeClusterDim, runtimeClusterShapes

# Bit 15 of the packed GSU kernel argument selects how the summation loop is cut
# up between the GSU groups, and the two layouts need different start offsets and
# strides:
#   GSUC == 0: the groups interleave every DepthU, so group g starts at iteration
#              g and then steps GSU iterations at a time.
#   GSUC == 1: each group owns a contiguous run, so group g starts after every
#              lower group's run and then steps one iteration at a time.
GSUC_BIT = 0x8000

# TTMP6 on gfx1250: the workgroup's position in its cluster (x in [3:0], y in [7:4]) and the
# launched cluster extents minus 1 (x in [15:12], y in [19:16]).
TTMP6_POS_OFFSET = (0, 4)
TTMP6_EXTENT_OFFSET = (12, 16)


def gl2Geometry(coalescedBytes: int, perpendicularDim: int, numCooperativeThreads: int,
                globalPrefetchSize: int) -> dict:
    """The cooperative prefetch block: ncp rows of ncc chunks (nc), nl instructions per thread.

    Instruction i covers chunks [i * ncPerInst, i * ncPerInst + threads). A single instruction
    with more threads than chunks shifts the thread index right by shiftBits so the surplus
    threads repeat chunks instead of running past the block.
    """
    ncc = max(1, (coalescedBytes + globalPrefetchSize - 1) // globalPrefetchSize)
    nc = perpendicularDim * ncc
    nl = max(1, ceil(nc / numCooperativeThreads))
    ncPerInst = ceil(nc / nl)
    shiftBits = int(log2(numCooperativeThreads // ncPerInst)) if nl == 1 else 0
    return dict(ncp=perpendicularDim, ncc=ncc, nc=nc, nl=nl, ncPerInst=ncPerInst, shiftBits=shiftBits)


# A per-cluster-shape value of a runtime ClusterDim kernel, computed in the prologue from the
# launched extents. Axis 0 is x (ClusterDim[0]), axis 1 is y, and "key" is both. u is the
# extent minus 1 as TTMP6 holds it.
#   ("const", v)
#   ("affine", axis, a, b):          a * u + b
#   ("lut", axis, width, table):     field u of table, width bits per field
#   ("runs", axis, default, steps):  default, replaced by v for each (threshold, v) in steps
#                                    with threshold <= u (or <= the shape key)
def _shapeKey(x: int, y: int) -> int:
    return (x - 1) | ((y - 1) << 4)


def _shapeValuePoint(axis, x: int, y: int) -> int:
    return _shapeKey(x, y) if axis == "key" else (x, y)[axis] - 1


def evalShapeValuePlan(plan: tuple, x: int, y: int) -> int:
    kind = plan[0]
    if kind == "const":
        return plan[1]
    point = _shapeValuePoint(plan[1], x, y)
    if kind == "affine":
        return plan[2] * point + plan[3]
    if kind == "lut":
        width, table = plan[2], plan[3]
        return (table >> (point * width)) & ((1 << width) - 1)
    value = plan[2]
    for threshold, v in plan[3]:
        if point >= threshold:
            value = v
    return value


def shapeValuePlanCost(plan: tuple) -> int:
    """Scalar instructions emitShapeValuePlan spends on plan, given the extents minus 1."""
    kind = plan[0]
    if kind == "const":
        return 1
    if kind == "affine":
        a, b = plan[2], plan[3]
        return 1 if a == 1 or b == 0 else 2
    if kind == "lut":
        width, table = plan[2], plan[3]
        movs = 0 if table < (1 << 32) else 2
        return movs + (0 if width == 1 else 1) + 2
    return 1 + 2 * len(plan[3]) + (2 if plan[1] == "key" else 0)


def planShapeValue(values: Mapping) -> tuple:
    """The cheapest plan that reproduces values, a {(x, y): int} over the launchable shapes."""
    distinct = set(values.values())
    if len(distinct) == 1:
        return ("const", distinct.pop())
    candidates = []
    for axis in (0, 1):
        byPoint = {}
        if any(byPoint.setdefault(_shapeValuePoint(axis, x, y), v) != v for (x, y), v in values.items()):
            continue
        points = sorted(byPoint)
        u0, u1 = points[0], points[1]
        if (byPoint[u1] - byPoint[u0]) % (u1 - u0) == 0:
            a = (byPoint[u1] - byPoint[u0]) // (u1 - u0)
            b = byPoint[u0] - a * u0
            if all(a * u + b == byPoint[u] for u in points):
                candidates.append(("affine", axis, a, b))
        if min(byPoint.values()) >= 0:
            width = max(1, max(byPoint.values()).bit_length())
            if (points[-1] + 1) * width <= 64:
                table = sum(v << (u * width) for u, v in byPoint.items())
                candidates.append(("lut", axis, width, table))
        candidates.append(_runsPlan(axis, byPoint))
    byKey = {_shapeKey(x, y): v for (x, y), v in values.items()}
    candidates.append(_runsPlan("key", byKey))
    return min(candidates, key=shapeValuePlanCost)


def _runsPlan(axis, byPoint: Mapping) -> tuple:
    points = sorted(byPoint)
    steps = [(p, byPoint[p]) for prev, p in zip(points, points[1:]) if byPoint[p] != byPoint[prev]]
    return ("runs", axis, byPoint[points[0]], steps)


def _literal(v: int):
    """v as an instruction literal: rocisa prints ints from 2^31 on as floats."""
    return hex(v) if v >= (1 << 31) else v


def emitShapeValuePlan(plan: tuple, dst, uSgpr: tuple, pairSgpr: int, comment: str) -> Module:
    """Compute plan into sgpr dst (an index or a name).

    uSgpr holds the x and y extents minus 1 and pairSgpr is an aligned sgpr pair the plan may
    clobber. dst must not be one of them.
    """
    mod = Module(f"runtime ClusterDim {comment}")
    kind = plan[0]
    if kind == "const":
        mod.add(SMovB32(dst=sgpr(dst), src=_literal(plan[1]), comment=f"{comment}, every cluster shape"))
        return mod
    axis = plan[1]
    point = sgpr(pairSgpr) if axis == "key" else sgpr(uSgpr[axis])
    if axis == "key":
        mod.add(SLShiftLeftB32(dst=point, shiftHex=4, src=sgpr(uSgpr[1]), comment="(y extent - 1) << 4"))
        mod.add(SOrB32(dst=point, src0=point, src1=sgpr(uSgpr[0]), \
            comment="cluster shape key = (x extent - 1) | (y extent - 1) << 4"))
    if kind == "affine":
        a, b = plan[2], plan[3]
        uName = "xy"[axis] + " extent - 1"
        if a == 1:
            if b == 0:
                mod.add(SMovB32(dst=sgpr(dst), src=point, comment=f"{comment} = {uName}"))
            else:
                mod.add(SAddI32(dst=sgpr(dst), src0=point, src1=b, comment=f"{comment} = {uName} + {b}"))
            return mod
        mod.add(SMulI32(dst=sgpr(dst), src0=point, src1=a, comment=f"{comment} = {a} * ({uName})" + (" ..." if b else "")))
        if b != 0:
            mod.add(SAddI32(dst=sgpr(dst), src0=sgpr(dst), src1=b, comment=f"... + {b}"))
        return mod
    if kind == "lut":
        width, table = plan[2], plan[3]
        uName = "xy"[axis] + " extent - 1"
        if width == 1:
            shift = point
        else:
            shift = sgpr(dst)
            mod.add(SMulI32(dst=shift, src0=point, src1=width, comment=f"field of {uName}, {width} bits each"))
        if table < (1 << 32):
            mod.add(SLShiftRightB32(dst=sgpr(dst), shiftHex=shift, src=hex(table), comment=f"{comment} table"))
            mod.add(SAndB32(dst=sgpr(dst), src0=sgpr(dst), src1=hex((1 << width) - 1), comment=comment))
            return mod
        mod.add(SMovB32(dst=sgpr(pairSgpr), src=hex(table & 0xFFFFFFFF), comment=f"{comment} table lo"))
        mod.add(SMovB32(dst=sgpr(pairSgpr + 1), src=hex(table >> 32), comment=f"{comment} table hi"))
        mod.add(SLShiftRightB64(dst=sgpr(pairSgpr, 2), shiftHex=shift, src=sgpr(pairSgpr, 2)))
        mod.add(SAndB32(dst=sgpr(dst), src0=sgpr(pairSgpr), src1=hex((1 << width) - 1), comment=comment))
        return mod
    default, steps = plan[2], plan[3]
    what = "shape key" if axis == "key" else "xy"[axis] + " extent - 1"
    mod.add(SMovB32(dst=sgpr(dst), src=_literal(default), comment=f"{comment} below the first step of {what}"))
    for threshold, value in steps:
        mod.add(SCmpGeU32(src0=point, src1=threshold, comment=f"{what} >= {threshold}?"))
        mod.add(SCSelectB32(dst=sgpr(dst), src0=_literal(value), src1=sgpr(dst), comment=f"{comment} = {value}"))
    return mod


class GL2PrefetchLoad(GL2Prefetch):
    asmCaps = {"HasGlobalPrefetch": True}
    globalModifiers = GLOBALModifiers(th=TemporalHint.TH_NT, scope=CacheScope.SCOPE_SE)

    def __call__(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping):
        pass

    def init(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping):
        if isRuntimeClusterDim(kernel["ClusterDim"]):
            self.initRuntimeClusterDim(writer, kernel, tp)
            return
        g = self.geometry(writer, kernel, tp, kernel["ClusterDim"])
        tp["gl2ncp"], tp["gl2ncc"], tp["gl2nc"], tp["gl2nl"] = g["ncp"], g["ncc"], g["nc"], g["nl"]

    def initRuntimeClusterDim(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping):
        """Prefetch geometry of every shape a runtime ClusterDim kernel can launch with.

        The kernel emits the most prefetch instructions any shape needs (gl2nl); a launch uses
        the first nl of its shape. When the coalesced extent follows the tile extent (TLU, MX
        scales), ncc varies with the shape (gl2RuntimeNcc), and the lane index is split by the
        launched ncc with a magic number (runtimeClusterShapeValues); gl2ncc is then the largest
        ncc. The rest is selected per shape in the prologue.
        """
        shapes = {cd: self.geometry(writer, kernel, tp, cd) for cd in runtimeClusterShapes(isPersistent(kernel))}
        nccs = {g["ncc"] for g in shapes.values()}
        tp["gl2RuntimeNcc"] = len(nccs) > 1
        tp["gl2Shapes"] = shapes
        tp["gl2ncc"] = max(nccs)
        tp["gl2nl"] = max(g["nl"] for g in shapes.values())
        tp["gl2nlMin"] = min(g["nl"] for g in shapes.values())

    def geometry(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping, clusterDim) -> dict:
        """The cooperative prefetch block of tp for a cluster of clusterDim workgroups (gl2Geometry)."""
        globalPrefetchSize: int = writer.states.regCaps["GlobalPrefetchSize"]
        tc: str = tp["tensorChar"]
        isMX: bool = tc.startswith("MX")
        isM: bool = tp.get("isM", False)
        # Cooperative prefetch spans the *whole* cluster: every workgroup in the
        # cluster contributes threads, and together they cover all the distinct
        # macro-tiles the cluster consumes rather than only the single tile one
        # workgroup uses for its own computation. Along the MT-selector axis
        # (WorkGroup0 for A, WorkGroup1 for B) the cluster spans numTileWGs
        # contiguous macro-tiles, so the tile dimension of the prefetched block
        # is scaled accordingly.
        # TODO: boundary clusters from the padded-WG edge-size path have fewer
        # than ClusterDim live workgroups, so this full-cluster count over-counts
        # the cooperative tile span and thread population. The effect is perf-only
        # (padded WGs early-exit and just skip their prefetch slice; real compute
        # data is loaded by each WG's own TDM load), so it is left unfixed for now.
        numCooperativeWGs: int = clusterDim[0] * clusterDim[1]
        numCooperativeThreads: int = numCooperativeWGs * kernel["NumThreads"]

        subTc: str = tc if isM else tc[-1]
        mt: int = kernel["MacroTile%s" % subTc]
        numTileWGs: int = clusterDim[tp["idx"]] if isM else (clusterDim[0] if subTc == "A" else clusterDim[1])
        bpe: float = tp["bpeGR"]

        if isMX:
            mxTile = mxFreeTile(kernel, tc)
            mxUnit = kernel["MatrixInstK"] // kernel["ProblemType"][f"MXBlock{subTc}"]
            # Convert the cluster free-dimension extent to MX scale-row units.
            coalescedDim = mxGl2CoalescedDim(mt, numTileWGs, mxUnit, mxTile)
            perpendicularDim = kernel["DepthU"] // kernel["MatrixInstK"]
        elif tp.get("isSwizzledTDM"):
            # gfx1250 pre-swizzled A/B is laid out as a sequence of free-dimension
            # MI rows. One row's DepthU slice is contiguous, while consecutive rows
            # are separated by MI*paddedK. Treat each row as the perpendicular
            # dimension and its cache regions as the coalesced dimension.
            du: int = kernel["_DepthU%s" % subTc]
            swizzleMi: int = SWIZZLE_BLOCK_ROWS
            rowSliceBytes: int = round(swizzleMi * du * bpe)
            assert mt % swizzleMi == 0, "swizzled-TDM MacroTile must contain whole MI rows"
            assert du % tp["swizzleK"] == 0, \
                "swizzled-TDM DepthU must contain whole swizzle-K blocks"
            assert rowSliceBytes % globalPrefetchSize == 0, \
                "swizzled-TDM DepthU row slice must contain whole GL2 cache regions"
            tp["gl2SwizzleMi"] = swizzleMi
            coalescedDim = swizzleMi * du
            perpendicularDim = mt * numTileWGs // swizzleMi
        else:
            du: int = kernel["_DepthU%s" % subTc]
            coalescedDim, perpendicularDim = (mt * numTileWGs, du) if tp["tlu"] else (du, mt * numTileWGs)

        return gl2Geometry(round(coalescedDim * bpe), perpendicularDim, numCooperativeThreads,
                           globalPrefetchSize)

    # Prefetch lead model for a multi-stage (HalfPLR) loop. A workgroup's GL2 prefetch requests
    # (one per GlobalPrefetchSize chunk) leave through the same request path as the tensor_load
    # that follows them. A tensor_load issued while prefetch chunks are still queued starts late
    # by their drain time, and the wave waits for it at s_wait_tensorcnt. The lead is the time
    # the group needs to drain before the load, plus a fixed margin.
    # Both values were measured on one gfx1250 part; they are not hardware constants.
    LEAD_CHUNKS_PER_CYCLE = 1   # request-path drain rate (microbenchmark: 1 chunk per cycle)
    LEAD_MARGIN_CYCLES = 75     # fixed margin chosen from GPU measurements: without it some
                                # kernels stayed slightly slower than with the constant lead

    @staticmethod
    def chunksPerInst(kernel: Mapping, tp: Mapping, clusterDim=None) -> list:
        """Prefetch chunks one workgroup issues, per instruction of tp.

        Instruction i covers chunks [i * ncPerInst, (i + 1) * ncPerInst) of the cluster's
        block (calculateStartAddr), shared evenly by the cluster's workgroups. A runtime
        ClusterDim kernel needs the launched clusterDim. It steps by tileStep
        (runtimeClusterSlotIdx), and its instructions past what that shape needs
        prefetch the last chunk again (one chunk per workgroup), or nothing under
        PrefetchGL2PadGuard.
        """
        if clusterDim is None:
            numCooperativeWGs: int = kernel["ClusterDim"][0] * kernel["ClusterDim"][1]
            nc: int = tp["gl2nc"]
            nl: int = tp["gl2nl"]
            ncPerInst: int = ceil(nc / nl)
            padding: list = []
        else:
            g = tp["gl2Shapes"][tuple(clusterDim)]
            numCooperativeWGs = clusterDim[0] * clusterDim[1]
            nc, nl = g["nc"], g["nl"]
            ncPerInst = GL2PrefetchLoad.runtimeStep(tp, clusterDim)
            padding = [0 if kernel["PrefetchGL2PadGuard"] else 1] * (tp["gl2nl"] - nl)
        return [ceil(min(ncPerInst, nc - i * ncPerInst) / numCooperativeWGs) for i in range(nl)] + padding

    @classmethod
    def leadCycles(cls, kernel: Mapping, tpList) -> int:
        """Cycles the prefetch group of one tensor_load needs ahead of it (PrefetchLeadCycles).

        The scheduler staggers the n prefetches over the lead in issue order (the j-th at
        lead * (n - j) / n), so every suffix j of the group must drain in its share of it.
        With the largest prefetches first the whole group (j = 0) binds. A runtime ClusterDim
        kernel takes the longest lead any cluster shape needs.
        """
        if isRuntimeClusterDim(kernel["ClusterDim"]):
            return max(cls._leadCycles([c for tp in tpList for c in cls.chunksPerInst(kernel, tp, cd)])
                       for cd in runtimeClusterShapes(isPersistent(kernel)))
        return cls._leadCycles([c for tp in tpList for c in cls.chunksPerInst(kernel, tp)])

    @classmethod
    def _leadCycles(cls, chunks: list) -> int:
        n = len(chunks)
        drain = 0.0
        for j in range(n):
            drain = max(drain, sum(chunks[j:]) / cls.LEAD_CHUNKS_PER_CYCLE * n / (n - j))
        return ceil(drain + cls.LEAD_MARGIN_CYCLES)

    @staticmethod
    def numIncSgpr(kernel: Mapping) -> int:
        """Width of GL2PrefetchInc{tc}: 2 sgprs (64-bit) if PrefetchGL2Inc64Bit, else 1."""
        return 2 if kernel["PrefetchGL2Inc64Bit"] else 1

    @staticmethod
    def useSAddr(kernel: Mapping) -> bool:
        """True if each tensor uses one sgpr pair base (GL2PrefetchBase{tc}) plus 32-bit vgpr offsets."""
        return kernel["PrefetchGL2SAddr"]

    @staticmethod
    def numAddrVgpr(kernel: Mapping) -> int:
        """Vgprs per GL2PrefetchAddr{tc}_{i}: a 32-bit offset in SAddr mode, else a 64-bit address."""
        return 1 if GL2PrefetchLoad.useSAddr(kernel) else 2

    def clearIncrement(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping) -> Module:
        """Zero the addr increment if SCC is set."""
        mod = Module()
        incName: str = f"GL2PrefetchInc{tp['tensorChar']}"
        if self.numIncSgpr(kernel) == 2:
            mod.add(SCMovB64(sgpr(incName, 2), 0))
        else:
            mod.add(SCMovB32(sgpr(incName), 0))
        return mod

    def isGSUEnabled(self, kernel: Mapping) -> bool:
        """True when the kernel emits the GSUOn paths, so GSU/GSUSumIdx are live."""
        return kernel["GlobalSplitU"] > 0 or kernel["GlobalSplitU"] == -1

    def calculateGSUIterOffset(self, writer: "KernelWriterAssembly", kernel: Mapping, \
                               dstSgprIdx: int, tmpSgprRes: ContinuousRegister) -> Module:
        """Unroll iteration at which this workgroup's GSU chunk starts.

        One unroll iteration is one DepthU step for every tensor, so the result is
        tensor independent and callers scale it by each tensor's own per-iteration
        byte increment. That keeps the chunk-layout math in one place instead of
        repeating it per tensor and per TLU/MX/metadata layout.

        Clobbers GSUSumIdx+1, which the GSU component also uses as scratch;
        computeLoadSrd and calculateLoopNumIterGsu both recompute it later.
        """
        mod = Module("gl2 prefetch GSU start iteration")
        depthU: int = kernel["DepthU"]
        gsucLabel = Label(writer.labels.getNameInc("GL2PrefetchGSUC"), "")
        gsucLabelEnd = Label(writer.labels.getNameInc("GL2PrefetchGSUC_End"), "")

        mod.addComment("gl2 prefetch GSU start iteration")
        mod.add(SAndB32(dst=sgpr(dstSgprIdx), src0=sgpr("GSU"), src1=hex(GSUC_BIT), \
            comment="SCC = (GSUC == 1) ?"))
        mod.add(SCBranchSCC1(labelName=gsucLabel.getLabelName(), comment="branch if GSUC == 1"))
        mod.add(SMovB32(dst=sgpr(dstSgprIdx), src=sgpr("GSUSumIdx"), \
            comment="interleaved chunks: startIter = GSUSumIdx"))
        mod.add(SBranch(gsucLabelEnd.getLabelName()))
        mod.add(gsucLabel)
        if kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]:
            # tail folding: GSU distributes ceil(K / DepthU) k-tiles (the partial one included)
            mod.add(SAddU32(dst=sgpr(dstSgprIdx), src0=sgpr("SizesSum"), src1=depthU - 1, \
                comment="TailFolding: SizesSum + DepthU - 1"))
            mod.add(SLShiftRightB32(dst=sgpr(dstSgprIdx), shiftHex=int(log2(depthU)), src=sgpr(dstSgprIdx), \
                comment="TailFolding: numIter = ceil(SizesSum / DepthU(%u))" % depthU))
        else:
            mod.add(SLShiftRightB32(dst=sgpr(dstSgprIdx), shiftHex=int(log2(depthU)), src=sgpr("SizesSum"), \
                comment="numIter = SizesSum / DepthU(%u)" % depthU))
        mod.add(writer.calculateLoopNumIterOffsetGsu(kernel, dstSgprIdx, tmpSgprRes))
        mod.add(SMovB32(dst=sgpr(dstSgprIdx), src=sgpr(tmpSgprRes.idx), \
            comment="contiguous chunks: startIter = accumulated iters of lower groups"))
        mod.add(gsucLabelEnd)
        return mod

    def applyGSUChunk(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping, \
                      gsuIterSgpr: int, baseSgprIdx: int, tmpSgprIdx: int, tmpVgprIdx: int) -> Module:
        """Move the prefetch base onto this workgroup's GSU chunk and widen the step.

        Both are multiples of the one-DepthU increment setIncrement produced, so
        the layout only has to be decoded once (calculateGSUIterOffset). The start
        offset must consume the unscaled increment, so the scaling happens after
        it and before the PGR pre-skip, which already steps by whole chunks.
        """
        mod = Module("gl2 prefetch GSU chunk offset")
        tc: str = tp["tensorChar"]
        incName: str = f"GL2PrefetchInc{tc}"
        is64: bool = self.numIncSgpr(kernel) == 2

        mod.addComment(f"gl2 prefetch GSU chunk offset of {tc}")
        mod.addModuleAsFlatItems(writer.s_mul_u64_u32(
            sgpr(tmpSgprIdx), sgpr(tmpSgprIdx + 1),
            sgpr(gsuIterSgpr), sgpr(incName),
            tmpVgprIdx, comment="gsuOffset = startIter * inc"))
        mod.add(SAddU64(sgpr(baseSgprIdx, 2), sgpr(baseSgprIdx, 2), sgpr(tmpSgprIdx, 2), \
            comment="skip to this WG's GSU chunk"))
        if is64:
            mod.add(SMulI32(sgpr(tmpSgprIdx), sgpr(gsuIterSgpr), sgpr(f"{incName}+1"), \
                comment="gsuOffset.hi = startIter * inc.hi"))
            mod.add(SAddU32(sgpr(baseSgprIdx + 1), sgpr(baseSgprIdx + 1), sgpr(tmpSgprIdx)))
        # Widen the step to the chunk stride. In 32-bit mode this mirrors
        # GlobalReadIncs on the real load path (GSU.graIncrements): a stride that
        # overflows 32 bits is already broken there.
        mod.add(SAndB32(dst=sgpr(tmpSgprIdx), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), \
            comment="Restore GSU"))
        mod.add(SAndB32(dst=sgpr(tmpSgprIdx + 1), src0=sgpr("GSU"), src1=hex(GSUC_BIT), \
            comment="SCC = (GSUC == 1) ?"))
        mod.add(SCMovB32(dst=sgpr(tmpSgprIdx), src=1, comment="stride stays DepthU if GSUC == 1"))
        if is64:
            mod.add(SMulI32(sgpr(tmpSgprIdx + 1), sgpr(f"{incName}+1"), sgpr(tmpSgprIdx), \
                comment="inc.hi * GSU chunk stride"))
            mod.add(SMulHIU32(sgpr(f"{incName}+1"), sgpr(incName), sgpr(tmpSgprIdx), \
                comment="carry of inc.lo * GSU chunk stride"))
            mod.add(SAddU32(sgpr(f"{incName}+1"), sgpr(f"{incName}+1"), sgpr(tmpSgprIdx + 1)))
        mod.add(SMulI32(sgpr(incName), sgpr(incName), sgpr(tmpSgprIdx), \
            comment="addr increment *= GSU chunk stride"))
        return mod

    def setIncrement(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping) -> Module:
        """Bytes the prefetch address advances for one DepthU step along K.

        This is the *unscaled* step. Under GSU, applyGSUChunk widens it to the
        workgroup's chunk stride once the start offset has consumed it.
        """
        mod = Module()
        tc: str = tp["tensorChar"]
        tIdx: int = tp['idx']
        isM: bool = tp.get("isM", False)
        subTc: str = tc if isM else tc[-1]
        bpe: float = tp["bpeGR"]
        du: int = kernel["_DepthU%s" % subTc]
        incName: str = f"GL2PrefetchInc{tc}"
        is64: bool = self.numIncSgpr(kernel) == 2
        if tc.startswith("MX"):
            mxTile = mxFreeTile(kernel, tc)
            kBytes = round(kernel["DepthU"] // kernel["ProblemType"][f"MXBlock{subTc}"] * bpe)
            if mxTile > 1:
                # 1D inc = Size * (DepthU/MXBlock) * bpe. 2D K-row pitch is
                # ceil(Size/MXBlockFree), as in calculateStartAddr; without it
                # CD4_2 PGL1 walks SizeJ (65536) through a 6144-byte MXSB buffer.
                mod.add(SAddU32(sgpr(incName), sgpr("Size%s"%INDEX_CHARS[tIdx]), mxTile - 1,
                    comment=f"ceil(Size/MXBlockFree({mxTile}))"))
                mod.add(SLShiftRightB32(sgpr(incName), hex(int(log2(mxTile))),
                    sgpr(incName), "MXS 2D: scale rows"))
                src0, src1 = sgpr(incName), kBytes
            else:
                src0, src1 = sgpr("Size%s"%INDEX_CHARS[tIdx]), kBytes
        elif tp.get("isSwizzledTDM"):
            # One DepthU step of a swizzled tensor spans MI*DepthU contiguous elements.
            swizzleMi: int = tp["gl2SwizzleMi"]
            mod.add(SMovB32(dst=sgpr(incName), src=round(swizzleMi * du * bpe), \
                comment=f"swizzled-TDM addr increment = MI({swizzleMi}) * DepthU({du}) * bpe({bpe})"))
            if is64:
                mod.add(SMovB32(dst=sgpr(f"{incName}+1"), src=0, comment="addr increment hi"))
            return mod
        elif tp["tlu"]:
            src0, src1 = writer.strideRef(subTc, 3), round(du * bpe)
        else:
            mod.add(SMovB32(dst=sgpr(incName), src=round(du * bpe), comment="addr increment"))
            if is64:
                mod.add(SMovB32(dst=sgpr(f"{incName}+1"), src=0, comment="addr increment hi"))
            return mod
        if is64:
            mod.addModuleAsFlatItems(writer.s_mul_u64_u32(
                sgpr(incName), sgpr(f"{incName}+1"), src0, src1, comment="addr increment"))
        else:
            mod.add(SMulI32(sgpr(incName), src0, src1, comment="addr increment"))
        return mod

    @staticmethod
    def runtimeClusterShapeValues(kernel: Mapping, tp: Mapping) -> dict:
        """The per-shape values runtimeClusterSlotIdx selects, each as {(x, y): value}.

        shiftBits is left out when no shape needs it. The instructions from gl2nlMin - 1 on
        run past the block for some shape and are clamped to its last chunk.
        """
        shapes = tp["gl2Shapes"]
        values = {"last": {cd: g["nc"] - 1 for cd, g in shapes.items()}}
        if tp["gl2nl"] > 1:
            if GL2PrefetchLoad.runtimeTileStep(tp):
                values["tileStep"] = {cd: ceil(g["nc"] // cd[tp["idx"]] / g["nl"]) for cd, g in shapes.items()}
            else:
                values["step"] = {cd: ceil(g["nc"] / g["nl"]) for cd, g in shapes.items()}
        if any(g["shiftBits"] for g in shapes.values()):
            values["shiftBits"] = {cd: g["shiftBits"] for cd, g in shapes.items()}
        if GL2PrefetchLoad.runtimeSlotGuard(kernel, tp):
            values["slots"] = {cd: g["nl"] for cd, g in shapes.items()}
        if tp["gl2RuntimeNcc"]:
            values["ncc"] = {cd: g["ncc"] for cd, g in shapes.items()}
            values["nccMagic"] = {cd: GL2PrefetchLoad.nccMagic(g["ncc"], g["nc"]) for cd, g in shapes.items()}
        return values

    NCC_MAGIC_SHIFT = 31

    @staticmethod
    def nccMagic(ncc: int, nc: int) -> int:
        """m with (idx * m) >> 31 == idx // ncc for every chunk index idx < nc.

        m = ceil(2^31 / ncc) overshoots 2^31 / ncc by e / ncc with e = m * ncc - 2^31 < ncc; the
        quotient stays exact while idx * e < 2^31. 31 rather than 32 bits keeps m = 2^31 for
        ncc = 1 in a register.
        """
        s = GL2PrefetchLoad.NCC_MAGIC_SHIFT
        m = -(-(1 << s) // ncc)
        assert (nc - 1) * (m * ncc - (1 << s)) < (1 << s), f"ncc magic inexact: ncc {ncc}, nc {nc}"
        return m

    @staticmethod
    def runtimeTileStep(tp: Mapping) -> bool:
        """True if every shape's block splits evenly over its tile extent, so the instructions
        of a runtime ClusterDim kernel step by tileStep * tileWGs; else by ceil(nc / nl)."""
        return all(g["nc"] % cd[tp["idx"]] == 0 for cd, g in tp["gl2Shapes"].items())

    @staticmethod
    def runtimeStep(tp: Mapping, clusterDim) -> int:
        """Chunks between consecutive instructions of a runtime ClusterDim kernel at clusterDim."""
        g = tp["gl2Shapes"][tuple(clusterDim)]
        if GL2PrefetchLoad.runtimeTileStep(tp):
            tileWGs: int = clusterDim[tp["idx"]]
            return tileWGs * ceil(g["nc"] // tileWGs / g["nl"])
        return ceil(g["nc"] / g["nl"])

    @staticmethod
    def runtimeSlotGuard(kernel: Mapping, tp: Mapping) -> bool:
        """True if issueLoad runs the instructions some shapes do not need under an EXEC guard."""
        return isRuntimeClusterDim(kernel["ClusterDim"]) and bool(kernel["PrefetchGL2PadGuard"]) \
            and tp["gl2nl"] > tp["gl2nlMin"]

    @staticmethod
    def persistentTileIdx(kernel: Mapping, dstSgpr: int, tIdx: int, extentMinus1) -> Module:
        """Cluster-local index of the tile this persistent work item processes.

        A peer past the tile edge is clamped to the edge tile (ClusterTileMapping.clampPhantomTile),
        so its WorkGroup{tIdx} is no longer the cluster base plus its TTMP6 position. The edge tile
        lies in the same cluster block, whose base is a multiple of the power-of-two extent.
        """
        assert all(cd[tIdx] & (cd[tIdx] - 1) == 0 for cd in runtimeClusterShapes(isPersistent(kernel)))
        mod = Module("persistent cluster-local tile idx")
        mod.add(SAndB32(dst=sgpr(dstSgpr), src0=sgpr(f"WorkGroup{tIdx}"), src1=extentMinus1, \
            comment="cluster-local idx of the (clamped) tile"))
        return mod

    def runtimeClusterSlotIdx(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping, \
                              tmpSgprRes: ContinuousRegister) -> Module:
        """The first cooperative chunk of every instruction, for the launched cluster shape.

        The static path's arithmetic with the shape read from TTMP6, except that instructions
        step by tileWGs * ceil(nc / tileWGs / nl) instead of ceil(nc / nl). nl depends only on
        the share extent, so the second factor is a one-axis value; the step is at most
        tileWGs - 1 chunks longer and still fits in the cluster's threads. A block that does not
        split evenly over the tile extent (TLU with MT * bpe not a multiple of the chunk size)
        steps by ceil(nc / nl) as is (runtimeTileStep). At GSU 1 the workgroup's
        position in TTMP6 is WorkGroup{0,1} % ClusterDim (ClusterAIDRemap keeps it), except for a
        persistent peer past the tile edge (persistentTileIdx), which still takes its own share.
        Leaves the cluster-local tile index in tmpSgprRes + 3, as the static path does, and under
        gl2RuntimeNcc the launched ncc and its magic number in tmpSgprRes + 4 and + 5.
        """
        mod = Module("gl2 prefetch runtime ClusterDim slot index")
        tc: str = tp["tensorChar"]
        tIdx: int = tp["idx"]
        nl: int = tp["gl2nl"]
        vgprAddrBaseName: str = f"GL2PrefetchAddr{tc}"
        vgprAddrName0: str = f"{vgprAddrBaseName}_0"
        t0, t1, t2, t3 = (tmpSgprRes.idx + i for i in range(4))
        values = self.runtimeClusterShapeValues(kernel, tp)

        with writer.allocTmpSgpr(4, 2, tag="gl2RuntimeClusterDim") as shapeRes:
            pair = shapeRes.idx
            shape = pair
            u = (shapeRes.idx + 2, shapeRes.idx + 3)
            plans = {name: planShapeValue(v) for name, v in values.items()}
            emit = lambda name, dst: emitShapeValuePlan(plans[name], dst, u, pair, name)

            mod.addComment(f"runtime ClusterDim: {tc} prefetch slots of the launched cluster shape")
            mod.add(SMovB32(dst=sgpr(shape), src="ttmp6", comment="launched cluster shape"))
            for axis in (0, 1):
                mod.add(SBfeU32(dst=sgpr(u[axis]), src0=sgpr(shape), src1=((4 << 16) | TTMP6_EXTENT_OFFSET[axis]), \
                    comment=f"cluster {'xy'[axis]} extent - 1"))
            mod.add(SBfeU32(dst=sgpr(t3), src0=sgpr(shape), src1=((4 << 16) | TTMP6_POS_OFFSET[tIdx]), \
                comment="cluster-local tile idx"))
            mod.add(SBfeU32(dst=sgpr(t2), src0=sgpr(shape), src1=((4 << 16) | TTMP6_POS_OFFSET[1 - tIdx]), \
                comment="cluster-local share idx"))
            mod.add(SAddU32(dst=sgpr(t1), src0=sgpr(u[1 - tIdx]), src1=1, comment="shareWGs"))
            mod.add(SMulI32(dst=sgpr(t1), src0=sgpr(t3), src1=sgpr(t1), comment="tile idx * shareWGs"))
            mod.add(SAddU32(dst=sgpr(t1), src0=sgpr(t1), src1=sgpr(t2), comment="flattened cluster WG idx"))
            mod.add(SMulI32(dst=sgpr(t0), src0=sgpr(t1), src1=kernel["NumThreads"], \
                comment="cluster WG idx * numThreads"))
            mod.add(VAddU32(vgpr(vgprAddrName0), vgpr("Serial"), sgpr(t0), comment="cooperative thread idx"))
            if "shiftBits" in plans:
                mod.add(emit("shiftBits", t2))
                mod.add(VLShiftRightB32(vgpr(vgprAddrName0), sgpr(t2), vgpr(vgprAddrName0), \
                    comment="shift inactive index"))
            if nl > 1:
                if "tileStep" in plans:
                    mod.add(emit("tileStep", t0))
                    mod.add(SAddU32(dst=sgpr(t1), src0=sgpr(u[tIdx]), src1=1, comment="tileWGs"))
                    mod.add(SMulI32(dst=sgpr(t0), src0=sgpr(t0), src1=sgpr(t1), \
                        comment="inst step = tileWGs * ceil(chunks per tile / insts)"))
                else:
                    mod.add(emit("step", t0))
                for i in range(1, nl):
                    mod.add(VAddU32(vgpr(f"{vgprAddrBaseName}_{i}"), vgpr(f"{vgprAddrBaseName}_{i-1}"), \
                        sgpr(t0), comment="inst index"))
            mod.add(emit("last", t1))
            for i in range(tp["gl2nlMin"] - 1, nl):
                addr = vgpr(f"{vgprAddrBaseName}_{i}")
                mod.add(VCmpGtU32(VCC(), addr, sgpr(t1), comment="overflow number of needed cachelines?"))
                mod.add(VCndMaskB32(addr, addr, sgpr(t1), VCC()))
            if isPersistent(kernel):
                mod.add(self.persistentTileIdx(kernel, t3, tIdx, sgpr(u[tIdx])))
            if "slots" in plans:
                mod.add(emit("slots", f"GL2PrefetchSlots{tc}"))
            if "ncc" in plans:
                mod.add(emit("ncc", tmpSgprRes.idx + 4))
                mod.add(emit("nccMagic", tmpSgprRes.idx + 5))
        return mod

    def calculateStartAddr(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping, \
                           gsuIterSgpr: Optional[int] = None, \
                           kStartSgprName: Optional[str] = None) -> Module:
        """Compute this workgroup's prefetch start addresses.

        gsuIterSgpr holds the shared GSU chunk start iteration from
        calculateGSUIterOffset, or None when the kernel has no GSU paths.
        kStartSgprName names the SGPR holding a StreamK work item's start
        iteration within its tile, or None when the work item starts at K=0.
        """
        mod = Module()
        globalPrefetchSize: int = writer.states.regCaps["GlobalPrefetchSize"]
        tc: str = tp["tensorChar"]
        tIdx: int = tp['idx']
        tlu: bool = tp["tlu"]
        isMX: bool = tc.startswith("MX")
        isSwizzledTDM: bool = bool(tp.get("isSwizzledTDM"))
        isM: bool = tp.get("isM", False)
        subTc: str = tc if isM else tc[-1]
        mt: int = kernel["MacroTile%s" % subTc]
        bpe: float = tp["bpeGR"]
        tileStride: str | RegisterContainer = writer.strideRef(subTc, tIdx)
        unrollStride: str | RegisterContainer = writer.strideRef(subTc, 3)
        perpStride: str | RegisterContainer = unrollStride if tlu else tileStride
        # WorkGroup{tIdx} selects the macro-tile; the other cluster axis is the
        # cooperative sharing axis. The whole cluster cooperates on the prefetch.
        sgprTileWgName: str = f"WorkGroup{tIdx}"
        sgprShareWgName: str = f"WorkGroup{1 - tIdx}"
        sgprSizeFreeName: str = f"Size{INDEX_CHARS[tIdx]}"
        numThreads: int = kernel["NumThreads"]
        vgprAddrBaseName: str = f"GL2PrefetchAddr{tc}"
        vgprAddrName0: str = f"{vgprAddrBaseName}_0"
        runtimeCD: bool = isRuntimeClusterDim(kernel["ClusterDim"])
        numTileWGs: int = kernel["ClusterDim"][tIdx]
        numShareWGs: int = kernel["ClusterDim"][1 - tIdx]
        ncc: int = tp["gl2ncc"]
        runtimeNcc: bool = runtimeCD and tp["gl2RuntimeNcc"]
        nl: int = tp["gl2nl"]
        if not runtimeCD:
            numCooperativeThreads: int = numTileWGs * numShareWGs * numThreads
            nc: int = tp["gl2nc"]
            ncPerInst: int = ceil(nc / nl)
            inactiveShiftBits: int = int(log2(numCooperativeThreads // ncPerInst))
        useSAddr: bool = self.useSAddr(kernel)
        # + the launched ncc and its magic number (runtimeClusterSlotIdx)
        numTmpSgpr = 6 if runtimeNcc else 4
        # TailFolding's K-index clamp: an MX scale keeps its perp stride in idx2, so its clamp limit goes to idx3
        # (the cluster-local tile index, recomputed for the MT offset after the address loop) and its scratch to
        # idx0 (the MT offset, also rebuilt there)
        foldKClampMX: bool = kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"] and isMX
        tmpVgprIdx = writer.vgprPool.checkOutAligned(2, 2)
        tmpVgprCoalIdx = writer.vgprPool.checkOutAligned(1, 1)
        if isMX:
            mxUnit: int = kernel["MatrixInstK"] // kernel["ProblemType"][f"MXBlock{subTc}"]
            mxTile: int = mxFreeTile(kernel, tc)

        mod.addComment(f"gl2 prefetch calc start addr of {tc}")
        with writer.allocTmpSgpr(numTmpSgpr, 2) as tmpSgprRes:
            tmpSgprIdx0 = tmpSgprRes.idx
            tmpSgprIdx1 = tmpSgprRes.idx + 1
            tmpSgprIdx2 = tmpSgprRes.idx + 2
            tmpSgprIdx3 = tmpSgprRes.idx + 3
            # K-index clamp limit and scratch (MX: idx3 / idx0, see foldKClampMX above)
            kLimIdx, kTmpIdx = (tmpSgprIdx3, tmpSgprIdx0) if foldKClampMX else (tmpSgprIdx2, tmpSgprIdx3)
            if runtimeCD:
                mod.add(self.runtimeClusterSlotIdx(writer, kernel, tp, tmpSgprRes))
            else:
                # Cooperative thread index over the whole cluster. Flatten this
                # workgroup's cluster-local (tile, share) position into a single index
                # and offset the wave's Serial by it, so the cluster's threads jointly
                # enumerate all cooperative chunks. tmpSgprIdx3 keeps the cluster-local
                # tile index; the cluster's base macro-tile (WorkGroup{tIdx} minus it)
                # is recovered from it for the MT offset below.
                mod.add(scalarStaticRemainder(tmpSgprIdx0, tmpSgprIdx3, sgprTileWgName, numTileWGs, \
                    tmpSgprRes, comment="cluster-local tile idx"))
                mod.add(scalarStaticRemainder(tmpSgprIdx0, tmpSgprIdx0, sgprShareWgName, numShareWGs, \
                    tmpSgprRes, comment="cluster-local share idx"))
                mod.add(SMulI32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx3), numShareWGs, \
                    comment="tile idx * shareWGs"))
                mod.add(SAddU32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx0), \
                    comment="flattened cluster WG idx"))
                mod.add(SMulI32(sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx1), numThreads, \
                    comment="cluster WG idx * numThreads"))
                mod.add(VAddU32(vgpr(vgprAddrName0), vgpr("Serial"), sgpr(tmpSgprIdx0), \
                    comment="cooperative thread idx"))
                if inactiveShiftBits > 0:
                    assert nl == 1, "Should only have one inst if inactiveShiftBits > 0"
                    mod.add(VLShiftRightB32(vgpr(vgprAddrName0), inactiveShiftBits, vgpr(vgprAddrName0), \
                        comment="shift inactive index"))
                else:
                    for i in range(1, nl):
                        src = f"{vgprAddrBaseName}_{i-1}"
                        dst = f"{vgprAddrBaseName}_{i}"
                        mod.add(VAddU32(vgpr(dst), vgpr(src), ncPerInst, comment="inst index"))
                # the last inst may contain overflow address, we need to mask it
                vgprAddrNameLast = f"{vgprAddrBaseName}_{(nl-1)}"
                mod.add(VCmpGtU32(VCC(), vgpr(vgprAddrNameLast), nc-1, comment="overflow number of needed cachelines?"))
                mod.add(VCndMaskB32(vgpr(vgprAddrNameLast), vgpr(vgprAddrNameLast), nc-1, VCC()))

            # MT offset & edge limit (in units of elements). The offset is the
            # cluster's base macro-tile (WorkGroup{tIdx} floored to the cluster,
            # i.e. minus the cluster-local tile idx kept in tmpSgprIdx3), since the
            # cooperative block now spans all numTileWGs tiles the cluster covers.
            mod.add(SSubI32(sgpr(tmpSgprIdx0), sgpr(sgprTileWgName), sgpr(tmpSgprIdx3), \
                comment="cluster base tile"))
            if isMX:
                if mxTile > 1:
                    # Convert the cluster macro-tile index to M/N coordinate,
                    # then convert it to scale-row coordinate.
                    mod.add(SMulI32(sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx0), mt,
                                    comment=f"clusterBaseTile * MT({mt})"))
                    mod.add(SLShiftRightB32(sgpr(tmpSgprIdx0), hex(int(log2(mxTile))),
                                           sgpr(tmpSgprIdx0),
                                           f"MXS 2D: / MXBlockFree({mxTile})"))
                    if mxUnit != 1:
                        mod.add(SMulI32(sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx0), mxUnit,
                                        comment=f"scale row * mxUnit({mxUnit})"))
                else:
                    mod.add(SMulI32(sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx0), mxUnit * mt,
                                    comment=f"clusterBaseTile * mxUnit({mxUnit}) * MT({mt})"))
                if mxTile > 1:
                    # Maximum scale-row offset from the cluster base.
                    mod.add(SAddU32(sgpr(tmpSgprIdx1), sgpr(sgprSizeFreeName), mxTile - 1,
                                    comment=f"ceil(Size/MXBlockFree({mxTile}))"))
                    mod.add(SLShiftRightB32(sgpr(tmpSgprIdx1), hex(int(log2(mxTile))),
                                           sgpr(tmpSgprIdx1), "scale rows"))
                    mod.add(SSubI32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), 1))
                    if mxUnit != 1:
                        mod.add(SMulI32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), mxUnit))
                    mod.add(SSubI32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx0), comment="max offset inside cluster tiles"))
                else:
                    mod.add(SSubI32(sgpr(tmpSgprIdx1), sgpr(sgprSizeFreeName), 1))
                    mod.add(SMulI32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), mxUnit))
                    mod.add(SSubI32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx0), comment="max offset inside cluster tiles"))
            elif isSwizzledTDM:
                # Convert the cluster's base macro-tile and the free-dimension edge
                # from elements to outer MI-row coordinates. The host pads the free
                # dimension to a whole MI row, so the last partially populated row
                # is a valid prefetch target.
                swizzleMi: int = tp["gl2SwizzleMi"]
                assert swizzleMi > 0 and (swizzleMi & (swizzleMi - 1)) == 0, \
                    "swizzled-TDM MI free dimension must be a power of two"
                mod.add(SMulI32(sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx0), mt // swizzleMi, \
                    comment=f"clusterBaseTile * MT({mt}) / MI({swizzleMi})"))
                mod.add(SSubI32(sgpr(tmpSgprIdx1), sgpr(sgprSizeFreeName), 1))
                mod.add(SLShiftRightB32(sgpr(tmpSgprIdx1), int(log2(swizzleMi)), sgpr(tmpSgprIdx1), \
                    comment=f"last valid outer MI({swizzleMi}) row"))
                mod.add(SSubI32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx0), \
                    comment="max outer MI row inside cluster tiles"))
            else:
                mod.add(SMulI32(sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx0), mt, comment=f"clusterBaseTile * MT({mt})"))
                mod.add(SSubI32(sgpr(tmpSgprIdx1), sgpr(sgprSizeFreeName), 1))
                mod.add(SSubI32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx0), comment="max offset inside cluster tiles"))

            # Swizzled A/B rows are separated by MI*paddedK elements. Compute that
            # physical stride directly in bytes so fractional element sizes do not
            # lose precision by scaling the row coordinate before multiplication.
            if isSwizzledTDM:
                padK: int = tp["swizzlePadK"]
                swizzleMi: int = tp["gl2SwizzleMi"]
                assert padK > 0 and (padK & (padK - 1)) == 0, \
                    "swizzled-TDM K padding must be a power of two"
                perpStride = sgpr(tmpSgprIdx2)
                mod.add(SAddU32(perpStride, sgpr("SizeL"), padK - 1, \
                    comment=f"paddedK = SizeL + padK({padK}) - 1"))
                mod.add(SAndB32(perpStride, perpStride, hex(0xFFFFFFFF & ~(padK - 1)), \
                    comment="paddedK = alignUp(SizeL, padK)"))
                mod.add(SMulI32(perpStride, perpStride, round(swizzleMi * bpe), \
                    comment=f"swizzled row stride bytes = MI({swizzleMi}) * paddedK * bpe({bpe})"))
            # will we have MX stride later?
            elif isMX:
                perpStride = sgpr(tmpSgprIdx2)
                if mxTile > 1:
                    # Host 2D is [K_blocks][scale_rows]; pitch to the next K-block
                    # is Size/MXBlockFree, not Size (1D M/N).
                    mod.add(SAddU32(perpStride, sgpr(sgprSizeFreeName), mxTile - 1,
                                    comment=f"ceil(Size/MXBlockFree({mxTile}))"))
                    mod.add(SLShiftRightB32(perpStride, hex(int(log2(mxTile))), perpStride,
                                           "MXS 2D perp stride"))
                    if mxUnit != 1:
                        mod.add(SMulI32(perpStride, perpStride, mxUnit, "MX perp stride * mxUnit"))
                else:
                    mod.add(SMulI32(perpStride, sgpr(sgprSizeFreeName), mxUnit, f"MX perp stride"))
            # TailFolding runs the unroll loop once even for K < DepthU, and that iteration prefetches
            # k-tile 0: keep its K index inside K (a no-op once K >= DepthU).
            foldKClamp: bool = kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]
            if foldKClamp:
                mod.add(SSubU32(sgpr(kLimIdx), sgpr("SizesSum+%u" % writer.states.unrollIdx), 1, comment="TailFolding: last K index"))
                # an MX scale's K index (its perp index) counts MatrixInstK groups
                kUnitShift: int = int(log2(kernel["MatrixInstK"])) if isMX else 0
                if isMX:
                    mod.add(SLShiftRightB32(dst=sgpr(kLimIdx), shiftHex=hex(kUnitShift), src=sgpr(kLimIdx),
                                            comment="TailFolding: last scale K group = (K-1) / MatrixInstK(%u)" % kernel["MatrixInstK"]))
                if writer.tailFoldGsu(kernel) or kStartSgprName is not None:
                    # this GSU split's first k-tile (calculateGSUIterOffset: GSUC ? contiguous : GSUSumIdx) * DU, or
                    # the StreamK work unit's first k-tile (StreamKLocalStart, added to the base after this clamp)
                    startSgpr = sgpr(kStartSgprName) if kStartSgprName is not None else None
                    if startSgpr is None:
                        assert gsuIterSgpr is not None, "TailFolding with GSU needs the GSU start iteration"
                        startSgpr = sgpr(gsuIterSgpr)
                    mod.add(SLShiftLeftB32(dst=sgpr(kTmpIdx), shiftHex=hex(int(log2(kernel["DepthU"])) - kUnitShift), src=startSgpr,
                                           comment="TailFolding: split start = start k-tile * DU" + (" / MatrixInstK" if isMX else "")))
                    mod.add(SSubI32(sgpr(kLimIdx), sgpr(kLimIdx), sgpr(kTmpIdx), comment="TailFolding: last K index from the split start"))
                    mod.add(SMaxI32(dst=sgpr(kLimIdx), src0=sgpr(kLimIdx), src1=0, comment="TailFolding: >= 0"))
            for i in range(nl):
                vgprAddrName = f"{vgprAddrBaseName}_{i}"
                vgprAddrNameHi = vgprAddrName + "+1"
                if ncc > 1:
                    mod.add(VMovB32(vgpr(tmpVgprCoalIdx), vgpr(vgprAddrName)))
                    if runtimeNcc:
                        nccSgpr, magicSgpr = sgpr(tmpSgprRes.idx + 4), sgpr(tmpSgprRes.idx + 5)
                        mod.add(VMulHIU32(vgpr(tmpVgprIdx + 1), vgpr(vgprAddrName), magicSgpr, \
                            comment="idx * launched ncc magic"))
                        mod.add(VMulLOU32(vgpr(tmpVgprIdx), vgpr(vgprAddrName), magicSgpr))
                        mod.add(VLShiftRightB64(dst=vgpr(tmpVgprIdx, 2), shiftHex=self.NCC_MAGIC_SHIFT, \
                            src=vgpr(tmpVgprIdx, 2), comment="perp = idx / launched ncc"))
                        mod.add(VMovB32(vgpr(vgprAddrName), vgpr(tmpVgprIdx)))
                        mod.add(VMulLOU32(vgpr(tmpVgprIdx), vgpr(vgprAddrName), nccSgpr, comment="perp * ncc"))
                        mod.add(VSubU32(vgpr(tmpVgprCoalIdx), vgpr(tmpVgprCoalIdx), vgpr(tmpVgprIdx), \
                            comment="coal = idx % launched ncc"))
                    else:
                        mod.add(vectorStaticDivideAndRemainder(vgprAddrName, tmpVgprCoalIdx, tmpVgprCoalIdx, \
                            ncc, ContinuousRegister(tmpVgprIdx, 2), comment="coal/perp index calc"))
                    # Swizzled addresses are built directly in bytes (no trailing bpe scale).
                    coalScale = globalPrefetchSize if isSwizzledTDM else round(globalPrefetchSize / bpe)
                    mod.add(VMulLOU32(vgpr(tmpVgprCoalIdx), vgpr(tmpVgprCoalIdx), coalScale, \
                        comment="cache-region byte offset" if isSwizzledTDM else "coal * globalPrefetchSize / bpe"))
                else:
                    mod.add(VMovB32(vgpr(tmpVgprCoalIdx), 0, comment="coalesced index"))
                
                # edge protection (swizzled: clamp the outer MI-row index)
                if (isMX or tlu) and not isSwizzledTDM:
                    mod.add(VCmpGtU32(VCC(), vgpr(tmpVgprCoalIdx), sgpr(tmpSgprIdx1), comment="> edge limit?"))
                    mod.add(VCndMaskB32(vgpr(tmpVgprCoalIdx), vgpr(tmpVgprCoalIdx), sgpr(tmpSgprIdx1), VCC()))
                else:
                    mod.add(VCmpGtU32(VCC(), vgpr(vgprAddrName), sgpr(tmpSgprIdx1), comment="> edge limit?"))
                    mod.add(VCndMaskB32(vgpr(vgprAddrName), vgpr(vgprAddrName), sgpr(tmpSgprIdx1), VCC()))
                if foldKClamp:
                    kIdx = vgprAddrName if (tlu or isMX) else tmpVgprCoalIdx
                    mod.add(VCmpGtU32(VCC(), vgpr(kIdx), sgpr(kLimIdx), comment="TailFolding: past K?"))
                    mod.add(VCndMaskB32(vgpr(kIdx), vgpr(kIdx), sgpr(kLimIdx), VCC()))
                if useSAddr:
                    if tc == "B" and kernel["ProblemType"]["FusedA2A"] == "A2AGemm" and writer.a2aGL2(kernel):
                        mod.add(VMovB32(vgpr(f"GL2PrefetchRowB_{i}"), vgpr(vgprAddrName), comment="token row"))
                    # the per-lane byte offset must fit in 32 bits
                    mod.add(VMulLOU32(vgpr(vgprAddrName), vgpr(vgprAddrName), perpStride, comment="perp *= stride"))
                    mod.add(VAddU32(vgpr(vgprAddrName), vgpr(vgprAddrName), vgpr(tmpVgprCoalIdx), comment="coal + perp"))
                    if not isSwizzledTDM:
                        mod.add(vectorMultiplyBpe(vgprAddrName, vgprAddrName, bpe, comment="scale by bpe"))
                    continue
                # perp stride
                mod.add(VMulHIU32(vgpr(vgprAddrNameHi), vgpr(vgprAddrName), perpStride, comment="perp *= stride"))
                mod.add(VMulLOU32(vgpr(vgprAddrName), vgpr(vgprAddrName), perpStride))
                # coal + perp
                mod.add(VAddCOU32(vgpr(vgprAddrName), VCC(), vgpr(vgprAddrName), vgpr(tmpVgprCoalIdx), comment="coal + perp"))
                mod.add(VAddCCOU32(vgpr(vgprAddrNameHi), VCC(), vgpr(vgprAddrNameHi), 0, VCC()))
                if not isSwizzledTDM:
                    mod.add(vectorMultiply64Bpe(vgprAddrName, vgprAddrName, bpe, tmpVgprIdx, comment="scale by bpe"))

            # MT offset (in units of bytes). Moved out of the tmp sgprs here because
            # resolving a pointer-array base below needs all four of them. SAddr
            # parks it in the scalar base, which the base is added to at the end.
            if isMX:
                if foldKClampMX and runtimeCD:
                    # the K-index clamp limit took idx3: reread the cluster-local tile index
                    mod.add(SMovB32(dst=sgpr(tmpSgprIdx3), src="ttmp6", comment="launched cluster shape"))
                    persistent: bool = isPersistent(kernel)
                    mod.add(SBfeU32(dst=sgpr(tmpSgprIdx3), src0=sgpr(tmpSgprIdx3), \
                        src1=((4 << 16) | (TTMP6_EXTENT_OFFSET if persistent else TTMP6_POS_OFFSET)[tIdx]), \
                        comment="cluster extent - 1" if persistent else "cluster-local tile idx"))
                    if persistent:
                        mod.add(self.persistentTileIdx(kernel, tmpSgprIdx3, tIdx, sgpr(tmpSgprIdx3)))
                elif foldKClampMX:
                    # the K-index clamp limit took idx3: recompute the cluster-local tile index
                    mod.add(scalarStaticRemainder(tmpSgprIdx0, tmpSgprIdx3, sgprTileWgName, numTileWGs, \
                        tmpSgprRes, comment="cluster-local tile idx"))
                # The 32-bit scale-unit offset above only feeds the edge limit; it
                # wraps once Size * mxUnit reaches 2^32. Rebuild it in 64 bits from
                # the tile's start element, which fits.
                mod.add(SSubI32(sgpr(tmpSgprIdx0), sgpr(sgprTileWgName), sgpr(tmpSgprIdx3), \
                    comment="cluster base tile"))
                mod.add(SMulI32(sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx0), mt, comment=f"clusterBaseTile * MT({mt})"))
                if mxTile > 1:
                    mod.add(SLShiftRightB32(sgpr(tmpSgprIdx0), hex(int(log2(mxTile))), sgpr(tmpSgprIdx0),
                                           f"MXS 2D: / MXBlockFree({mxTile})"))
                if mxUnit != 1:
                    mod.addModuleAsFlatItems(writer.s_mul_u64_u32(
                        sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx1),
                        sgpr(tmpSgprIdx0), mxUnit,
                        tmpVgprIdx, comment=f"scale row * mxUnit({mxUnit})"))
                else:
                    mod.add(SMovB32(sgpr(tmpSgprIdx1), 0, comment="MT offset hi"))
                mod.add(scalarMultiply64Bpe(tmpSgprIdx0, tmpSgprIdx0, bpe, tmpSgprIdx2))
            elif isSwizzledTDM:
                # tmpSgprIdx0 is an outer MI-row index; perpStride is already in bytes.
                mod.addModuleAsFlatItems(writer.s_mul_u64_u32(
                    sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx1),
                    sgpr(tmpSgprIdx0), perpStride,
                    tmpVgprIdx, comment="MI row * swizzled row stride bytes"))
            elif tlu:
                mod.add(SMovB32(sgpr(tmpSgprIdx1), 0, comment="MT offset hi"))
                mod.add(scalarMultiply64Bpe(tmpSgprIdx0, tmpSgprIdx0, bpe, tmpSgprIdx2))
            else:
                mod.add(scalarMultiplyBpe(tmpSgprIdx0, tmpSgprIdx0, bpe))
                mod.addModuleAsFlatItems(writer.s_mul_u64_u32(
                    sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx1),
                    sgpr(tmpSgprIdx0), perpStride,
                    tmpVgprIdx, comment="*= stride"))
            if useSAddr:
                mod.add(SMovB64(sgpr(f"GL2PrefetchBase{tc}", 2), sgpr(tmpSgprIdx0, 2), comment="MT offset"))
            else:
                for i in range(nl):
                    dst = f"{vgprAddrBaseName}_{i}"
                    mod.add(VAddNCU64(vgpr(dst, 2), vgpr(dst, 2), sgpr(tmpSgprIdx0, 2), comment="+ MT offset"))

            mod.add(SMovB64(dst=sgpr(tmpSgprIdx0, 2), src=sgpr("Address%s"%tc, 2), comment="base address"))
            # strided batch offset
            if kernel["ProblemType"]["Batched"]:
                assert kernel["ProblemType"]["StridedBatched"], "GL2Prefetch does not support StridedBatched=False"
                for batchIdx in kernel["ProblemType"]["IndicesBatch"]:
                    # packed index check
                    if batchIdx in kernel["ProblemType"]["IndicesFree"] or batchIdx not in tp['ia']:
                        continue
                    assert(batchIdx==2) # can only have one wg2 with a batch. Other dimensions should be packed into wg0/wg1
                    batchStrideName = "Stride%s%s"%(tc, writer.states.indexChars[batchIdx])
                    mod.add(scalarMultiplyBpe(tmpSgprIdx2, batchStrideName, bpe, comment="batchStride * bpe"))
                    mod.addModuleAsFlatItems(writer.s_mul_u64_u32(
                        sgpr(tmpSgprIdx2), sgpr(tmpSgprIdx3),
                        sgpr("WorkGroup2"), sgpr(tmpSgprIdx2),
                        tmpVgprIdx, comment="batch offset * wg2"))
                    mod.add(SAddU64(sgpr(tmpSgprIdx0, 2), sgpr(tmpSgprIdx0, 2), sgpr(tmpSgprIdx2, 2)))
                # Same condition as _resolveTDMGlobalAddr: MX scales and metadata
                # stay direct pointers with a batch stride.
                if tc in ("A", "B") and kernel["ProblemType"]["SupportUserArgs"] \
                        and not kernel["ProblemType"]["GroupedGemm"]:
                    mod.add(self.resolvePointerArrayBase(writer, tc, tmpSgprIdx0, tmpSgprIdx2))
            # GSU chunk offset. Must precede the PGR pre-skip: it consumes the
            # unscaled increment and leaves behind the chunk-strided one that the
            # pre-skip and every in-loop increment then use.
            if gsuIterSgpr is not None:
                mod.add(self.applyGSUChunk(writer, kernel, tp, gsuIterSgpr, \
                    tmpSgprIdx0, tmpSgprIdx2, tmpVgprIdx))
            if kStartSgprName is not None:
                incName: str = f"GL2PrefetchInc{tc}"
                mod.addModuleAsFlatItems(writer.s_mul_u64_u32(
                    sgpr(tmpSgprIdx2), sgpr(tmpSgprIdx3),
                    sgpr(kStartSgprName), sgpr(incName),
                    tmpVgprIdx, comment="kOffset = kStart * inc"))
                mod.add(SAddU64(sgpr(tmpSgprIdx0, 2), sgpr(tmpSgprIdx0, 2), sgpr(tmpSgprIdx2, 2), \
                    comment="skip to this work item's K start"))
                if self.numIncSgpr(kernel) == 2:
                    mod.add(SMulI32(sgpr(tmpSgprIdx2), sgpr(kStartSgprName), sgpr(f"{incName}+1"), \
                        comment="kOffset.hi = kStart * inc.hi"))
                    mod.add(SAddU32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx2)))

            # add all together
            if useSAddr:
                mod.add(SAddU64(sgpr(f"GL2PrefetchBase{tc}", 2), sgpr(f"GL2PrefetchBase{tc}", 2), \
                    sgpr(tmpSgprIdx0, 2), comment="scalar base addr = base + MT offset"))
            else:
                for i in range(tp["gl2nl"]):
                    dst = f"{vgprAddrBaseName}_{i}"
                    mod.add(VAddNCU64(vgpr(dst, 2), vgpr(dst, 2), sgpr(tmpSgprIdx0, 2)))

        writer.vgprPool.checkIn(tmpVgprIdx)
        writer.vgprPool.checkIn(tmpVgprCoalIdx)
        return mod

    def resolvePointerArrayBase(self, writer: "KernelWriterAssembly", tc: str, \
                                baseSgprIdx: int, tmpSgprIdx: int) -> Module:
        """Under ArgType == 3 Address{tc} is a pointer array: overwrite the strided
        base in sgpr[baseSgprIdx:+1] with Address{tc}[WorkGroup2] + batchOffset{tc}.

        gfx1250 XNACK replay re-reads the base of an outstanding scalar load, so
        each load's base is disjoint from its destination, and the pointer load is
        drained before the batchOffset load overwrites its base pair.
        """
        mod = Module(f"gl2 prefetch general batched base of {tc}")
        doneLabel = Label(writer.labels.getNameInc(f"GL2PrefetchBatchBase{tc}_End"), "")

        writer.cmpNamedArgTypeEq(mod, 3, "ArgType == 3 for General Batched GEMM")
        mod.add(SCBranchSCC0(labelName=doneLabel.getLabelName(), comment="strided batch keeps the strided base"))
        # A/B may be null when K == 0 or alpha == 0 (alpha == 0 zeroes SizesSum), and
        # nothing is prefetched then. Alpha itself is not tested: with the bias reduced
        # from A/B, SizesSum is kept and the prefetch still reads A/B.
        mod.add(SMovB32(dst=sgpr(tmpSgprIdx), src=1, comment="check summation size"))
        for i in range(writer.states.numSgprSizesSum):
            mod.add(SMulI32(dst=sgpr(tmpSgprIdx), src0=sgpr(f"SizesSum+{i}"), src1=sgpr(tmpSgprIdx), \
                comment="check summation size"))
        mod.add(SCmpEQU32(src0=sgpr(tmpSgprIdx), src1=0, comment="skip pointer dereference when summation size is zero"))
        mod.add(SCBranchSCC1(labelName=doneLabel.getLabelName()))

        mod.add(SMulI32(dst=sgpr(tmpSgprIdx), src0=sgpr("WorkGroup2"), src1=8, \
            comment=f"offset of {tc}[batch] in the pointer array"))
        mod.add(SAddU32(dst=sgpr(tmpSgprIdx), src0=sgpr(tmpSgprIdx), src1=sgpr(f"Address{tc}+0"), \
            comment=f"&{tc}[batch] (low)"))
        mod.add(SAddCU32(dst=sgpr(tmpSgprIdx + 1), src0=sgpr(f"Address{tc}+1"), src1=0, \
            comment=f"&{tc}[batch] (high)"))
        mod.add(SLoadB64(dst=sgpr(baseSgprIdx, 2), base=sgpr(tmpSgprIdx, 2), soffset=0, \
            comment=f"base = {tc}[batch]"))
        mod.add(SWaitCnt(kmcnt=0, comment=f"wait for {tc}[batch]"))
        batchOffsetKernArgOffset: int = writer.states.batchOffsetAKernArgOffset if tc == "A" \
            else writer.states.batchOffsetBKernArgOffset
        mod.add(SLoadB64(dst=sgpr(tmpSgprIdx, 2), base=sgpr("KernArgAddress", 2), soffset=hex(batchOffsetKernArgOffset), \
            comment=f"batchOffset{tc}"))
        mod.add(SWaitCnt(kmcnt=0, comment=f"wait for batchOffset{tc}"))
        mod.add(SAddU64(sgpr(baseSgprIdx, 2), sgpr(baseSgprIdx, 2), sgpr(tmpSgprIdx, 2), \
            comment=f"base += batchOffset{tc}"))
        mod.add(doneLabel)
        return mod

    def issueLoad(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping) -> Module:
        mod = Module()
        tc: str = tp["tensorChar"]
        if self.useSAddr(kernel):
            vaddrs = [vgpr(f"GL2PrefetchAddr{tc}_{i}") for i in range(tp["gl2nl"])]
            saddr = sgpr(f"GL2PrefetchBase{tc}", 2)
        else:
            vaddrs = [vgpr(f"GL2PrefetchAddr{tc}_{i}", 2) for i in range(tp["gl2nl"])]
            saddr = sgpr("off", isOff=True)
        guardFrom: int = tp["gl2nlMin"] if self.runtimeSlotGuard(kernel, tp) else len(vaddrs)
        if guardFrom < len(vaddrs):
            assert kernel["WavefrontSize"] == 32, "PrefetchGL2PadGuard writes a wave32 EXEC"
        for i, vaddr in enumerate(vaddrs):
            if i < guardFrom:
                mod.add(GlobalPrefetchB8(vaddr, saddr, self.globalModifiers))
                continue
            mod.add(SCmpGtU32(src0=sgpr(f"GL2PrefetchSlots{tc}"), src1=i, \
                comment=f"launched cluster shape needs {tc} prefetch {i}?"))
            mod.add(SCSelectB32(dst=EXEC(), src0=-1, src1=0))
            mod.add(GlobalPrefetchB8(vaddr, saddr, self.globalModifiers))
            mod.add(SMovB32(dst=EXEC(), src=-1, comment="restore EXEC"))
        return mod

    def addOffset(self, kernel: Mapping, tp: Mapping, offsetSgpr: str | int, is64: bool) -> Module:
        """Advance every prefetch address of tp by the 32-bit (or 64-bit if is64) sgpr offsetSgpr."""
        mod = Module()
        tc: str = tp["tensorChar"]
        if self.useSAddr(kernel):
            base: str = f"GL2PrefetchBase{tc}"
            if is64:
                mod.add(SAddU64(sgpr(base, 2), sgpr(base, 2), sgpr(offsetSgpr, 2)))
            else:
                mod.add(SAddU32(sgpr(base), sgpr(base), sgpr(offsetSgpr)))
                mod.add(SAddCU32(sgpr(f"{base}+1"), sgpr(f"{base}+1"), 0))
            return mod
        for i in range(tp["gl2nl"]):
            addr = f"GL2PrefetchAddr{tc}_{i}"
            if is64:
                mod.add(VAddNCU64(vgpr(addr, 2), vgpr(addr, 2), sgpr(offsetSgpr, 2)))
            else:
                mod.add(VAddCOU32(vgpr(addr), VCC(), vgpr(addr), sgpr(offsetSgpr)))
                mod.add(VAddCCOU32(vgpr(f"{addr}+1"), VCC(), vgpr(f"{addr}+1"), 0, VCC()))
        return mod

    def incrementAddr(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping) -> Module:
        return self.addOffset(kernel, tp, f"GL2PrefetchInc{tp['tensorChar']}", self.numIncSgpr(kernel) == 2)
    
    def skipPGR(self, writer: "KernelWriterAssembly", kernel: Mapping, tp: Mapping) -> Module:
        """Skip PGR loads.

        PGR tiles are already loaded into vgpr/lds, no need to load it into cache again.
        """
        mod = Module()
        tc: str = tp["tensorChar"]
        inc = sgpr(f"GL2PrefetchInc{tc}")
        is64: bool = self.numIncSgpr(kernel) == 2
        pgr = kernel["PrefetchGlobalRead"]
        if pgr > 0:
            if pgr > 1:
                with writer.allocTmpSgpr(3 if is64 else 2, 2) as tmpSgprRes:
                    tmpSgprIdx0 = tmpSgprRes.idx
                    tmpSgprIdx1 = tmpSgprRes.idx + 1
                    mod.addModuleAsFlatItems(writer.s_mul_u64_u32(
                        sgpr(tmpSgprIdx0), sgpr(tmpSgprIdx1),
                        inc, pgr, comment="*= PGR"))
                    if is64:
                        tmpSgprIdx2 = tmpSgprRes.idx + 2
                        mod.add(SMulI32(sgpr(tmpSgprIdx2), sgpr(f"GL2PrefetchInc{tc}+1"), pgr, \
                            comment="inc.hi *= PGR"))
                        mod.add(SAddU32(sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx1), sgpr(tmpSgprIdx2)))
                    mod.addModuleAsFlatItems(self.addOffset(kernel, tp, tmpSgprIdx0, True))
            else:
                mod.addModuleAsFlatItems(self.incrementAddr(writer, kernel, tp))
        return mod
