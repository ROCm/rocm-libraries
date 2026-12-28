# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PrefetchGL2Write: before a work-group stores D, it touches the 256 B lines of D that it starts and does not fill.

-1 (auto, the default) turns it on in the kernels that support it, but for HalfPLR 3 (autoRule); 0 is off; 1 forces it
on where it is supported (rejectReason). A gfx1250 kernel name carries PGLW1 when it is on (Naming.py).

A store that fills part of a 256 B line waits until GL2 owns the line. A touch, a non-returning global_atomic_add_u32
of 0 issued well before the stores, lets GL2 fetch the line in the meantime. It leaves memory unchanged, so beta != 0
and C == D need no guard.

Which lines: the work-group stores bytes [A, E) of each column of its tile. It touches the 4 bytes at T = E & ~255 when
T >= A and (E & 255) >= 4. They are its own, so a touch reaches no element of another work-group, no LDD padding and
nothing outside D, and a line has at most one toucher. D and LDD * bpe have to be multiples of 256 (else the work-group
skips), so the test is the same for every column. With MacroTile0 * bpe a multiple of 256 (lastRowOnly) only the last
tile along M can touch, and none does in a launch with (M * bpe) & 255 < 4.

When: behind the work-group's last tensor load, which depends on its K-tiles n:

  at entry  K <= DepthU in kernels with clusters whose work-group ids are final there: behind the cluster_id s_getreg
            and the PrefetchGL2Entry block, a test (entryBranch) sends only the waves that can touch to the block
            (entryBlock).
  no-load loop (SuppressNoLoadLoop=0)
            at label_LoopEndL; one K-tile of PrefetchGlobalRead 2 in the prologue, behind its only tensor load.
  no no-load loop (SuppressNoLoadLoop=1)
            at the end of the unroll loop copy whose decremented counter equals the trigger min(n - 1,
            PrefetchGlobalRead): it issued the last load. One K-tile does not touch.

Except at entry the work-group decides in the prologue, right behind its last tensor load there, where the wait for the
first K-tile hides the work (decide). A touch in the loop is then the EXEC mask and the atomics.

Skipped at run time for ArgType != 0, GSU > 1 (the work-group stores partial sums), D or LDD * bpe not 256 B aligned,
M * bpe of 2^31 or more, LDD * bpe * NumThreads of 2^31 or more, at entry for a launch without clusters of the
compile-time ClusterDim, and in a kernel without clusters for a launch of more than MAX_COLUMNS columns of D.
"""

from math import ceil, log2

from rocisa.code import Label, Module
from rocisa.container import EXEC, GLOBALModifiers, sgpr, vgpr
from rocisa.enum import CacheScope
from rocisa.instruction import GlobalAtomicAddU32SaddrNoRet, SAddCU32, SAddU32, SAndB32, SBfeU32, SBranch, \
    SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SCmpGeI32, SCmpGeU32, SCmpGtU32, SCmpLeU32, SCmpLgU32, SCmpLtI32, \
    SCSelectB32, SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SMaxI32, SMinI32, SMinU32, SMovB32, SMulHIU32, \
    SMulI32, SOrB32, SSubI32, SSubU32, SWaitCnt, VAddU32, VAndB32, VMovB32, VMulLOU32, VReadfirstlaneB32

from ..ExecutionPolicy import isPersistent
from . import GL2EntryPrefetch

# PrefetchGL2Write=-1, an input only: resolve() turns it into 1 or 0 per kernel (autoRule).
AUTO = -1
LINE = 256
# Bytes of the touched dword, which must be the work-group's own.
TOUCH_BYTES = 4
# Columns of D (N * batches) up to which a kernel without clusters touches. Only the last stores of a launch are waited
# for, so in a launch of many columns the touches mostly add HBM traffic. Measured: slower from about this many columns
# on, while kernels with clusters still gain with four times as many.
MAX_COLUMNS = 1 << 16
# TemporalHintD of the stores that are non-temporal in GL2: NT, NT_RT, NT_HT, NT_WB.
NT_IN_GL2 = (1, 4, 6, 7)
# SGPRs of the block at entry: the 64-bit address, 4 temporaries, the columns and a lane mask.
NUM_ENTRY_SGPRS = 8
# VGPRs of a touch: the column offsets and the zero.
NUM_VGPRS = 2
# Where the work-group decides (decide): on the prologue's path that loads the second K-tile of PrefetchGlobalRead 2
# (n >= 2), on its path of one K-tile (which touches as well), behind the K-tile of PrefetchGlobalRead 1 (any n) or, for
# pgr1LoopDecide, on the path into the unroll loop (n >= 2).
DECIDE_PGR2, DECIDE_ONE_TILE, DECIDE_PGR1, DECIDE_PGR1_LOOP = "PGR2", "one K-tile", "PGR1", "PGR1, n >= 2"


def bpe(kernel):
    return int(kernel["ProblemType"]["DestDataType"].numBytes())


def numPasses(kernel):
    """Passes of NumThreads columns that cover the MacroTile1 columns of a tile (one SGPR lane mask each)."""
    return ceil(kernel["MacroTile1"] / kernel["NumThreads"])


def oddWaveColumns(kernel):
    """Columns per odd wave when the odd waves cover the tile's columns in one pass: lane l of wave 2j + 1 touches
    column j * c + l, so that the even waves (wave 0 signals the cluster barrier, and the even waves load A in many
    TDM kernels) take no touch. The instructions this saves them show in short kernels. None: lane c of pass p of
    every wave touches column p * NumThreads + c."""
    ws = kernel["WavefrontSize"]
    nw = kernel["NumThreads"] // ws
    if nw < 2:
        return None
    c = ceil(kernel["MacroTile1"] / (nw // 2))
    return c if c <= ws else None


def rejectReason(state, isa):
    """Why PrefetchGL2Write=1 cannot be generated, or None."""
    from ..KernelWriter import clusterBarrierSplitWaveLoop  # not at the top: KernelWriter imports the Components
    pt = state["ProblemType"]
    if tuple(isa) != (12, 5, 0):
        return "PrefetchGL2Write requires gfx1250"
    if isPersistent(state):
        return "PrefetchGL2Write does not support persistent kernels"
    if state["GlobalSplitU"] > 1:
        return "PrefetchGL2Write does not support a compile-time GlobalSplitU > 1: D holds partial sums"
    if not (state["enableTDMA"] and state["enableTDMB"] and state["PrefetchGlobalRead"]):
        return "PrefetchGL2Write requires tensor loads of A and B, the first ones ahead of the unroll loop " \
               "(PrefetchGlobalRead)"
    if pt["GroupedGemm"]:
        return "PrefetchGL2Write does not support GroupedGemm"
    if not pt["SupportUserArgs"]:
        return "PrefetchGL2Write requires SupportUserArgs: its ArgType guard reads the ArgType sgpr"
    if pt.get("FusedA2A", "Disabled") != "Disabled":
        return "PrefetchGL2Write does not support FusedA2A"
    if state["UseSubtileImpl"] or state.get("UseLoopModel", False):
        return "PrefetchGL2Write requires the default unroll loop (no subtile or loop model)"
    if state["AdaptiveGemmNTAB"]:
        return "PrefetchGL2Write requires one unroll loop (no AdaptiveGemmNTAB)"
    if clusterBarrierSplitWaveLoop(state):
        return "PrefetchGL2Write does not support a loop split by wave for the cluster barrier (HalfPLR with " \
               "InitCIterWmma 0)"
    # The touch has to run on the GL2 that the line's stores go to. Without clusters ClusterDim[0] is 1: no shared line.
    if (state["ClusterDim"][0] * state["MacroTile0"] * pt["DestDataType"].numBytes()) % LINE:
        return "PrefetchGL2Write requires that the work-groups sharing a D line are in one cluster: " \
               "ClusterDim[0] * MacroTile0 * bpe(D) must be a multiple of 256"
    if state.get("TemporalHintD", 0) in NT_IN_GL2:
        return "PrefetchGL2Write does not support D stores that are non-temporal in GL2 (TemporalHintD %u): they are " \
               "slow on a touched line" % state["TemporalHintD"]
    return None


def autoRule(state, isa):
    """PrefetchGL2Write=-1 generates the touches in every kernel that supports them (rejectReason) but for HalfPLR 3:
    those kernels are close to the VGPR limit, and one that runs out of registers cannot be generated."""
    return state.get("HalfPLR", 0) != 3 and rejectReason(state, isa) is None


def resolve(state, isa, mtypeNC):
    """Resolves the input PrefetchGL2Write of a derived solution: -1 (AUTO) becomes 1 where autoRule takes the kernel,
    else 0. On a target that may map memory non-coherent (mtypeNC: gfx1250-strict) it becomes 0: a touch relies on a
    line having one owner among the GL2s. Returns why a solution of 1 cannot be generated (rejectReason), or None."""
    if state["PrefetchGL2Write"] == AUTO:
        state["PrefetchGL2Write"] = 1 if not mtypeNC and autoRule(state, isa) else 0
    elif state["PrefetchGL2Write"] == 1:
        return rejectReason(state, isa)
    return None


def lastRowOnly(kernel):
    """With D and LDD * bpe 256 B aligned and MacroTile0 * bpe a multiple of 256, a full tile's column segments are
    whole lines: only a tile of fewer than MacroTile0 rows, the last along M, leaves a line open."""
    return kernel["MacroTile0"] * bpe(kernel) % LINE == 0


def oneTileTest(kernel):
    """openLoop sends one K-tile past the unroll loop and the no-load loop's touch (PrefetchGlobalRead 2,
    SuppressNoLoadLoop 0). Without the test K has at least two, of which a runtime GSU > 1 can leave one."""
    return kernel["AssertSummationElementMultiple"] % (kernel["DepthU"] * 2) != 0


def pgr1LoopDecide(writer, kernel):
    """PrefetchGlobalRead 1 and SuppressNoLoadLoop 0 when the block at entry covers every one K-tile (no tail loop): the
    work-group decides on the path into the unroll loop, behind openLoop's test for one K-tile, which jumps past the
    no-load loop's touch. One K-tile then runs none of the decide, which shows in short kernels."""
    return not kernel["SuppressNoLoadLoop"] and kernel["PrefetchGlobalRead"] == 1 and writer.states.pglwEntry \
        and kernel["NoTailLoop"]


def oneTileTouch(writer, kernel):
    """The prologue's path of one K-tile (PrefetchGlobalRead 2) decides and touches: SuppressNoLoadLoop 0, unless the
    block at entry covers every one K-tile (no tail loop)."""
    return not kernel["SuppressNoLoadLoop"] and oneTileTest(kernel) \
        and not (writer.states.pglwEntry and kernel["NoTailLoop"])


def _skipFullLastLine(module, kernel, sTmp, done):
    """Ahead of the other tests in a lastRowOnly kernel: branch to done when (M * bpe) & 255 < 4, as then no work-group
    of the launch touches (the last tile along M starts at a multiple of 256 B and ends at M * bpe)."""
    # The mask keeps the bits of M that make (M * bpe) & 255 at least TOUCH_BYTES; s_and leaves SCC = (result != 0).
    module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("SizesFree+0"), src1=(LINE - TOUCH_BYTES) // bpe(kernel),
                       comment="PrefetchGL2Write: (M * bpe) & 255 >= 4"))
    module.add(SCBranchSCC0(labelName=done.getLabelName(),
                            comment="the last D line is full or holds fewer than 4 bytes: no touch in the launch"))


def _skipUnlessPlainStore(module, writer, kernel, sTmp, done, argTypeRawSgpr=None):
    """Branch to done unless the work-group stores its tile of the GEMM's D: ArgType 0 and GSU 1. argTypeRawSgpr: the
    raw ArgType, at entry."""
    if argTypeRawSgpr is not None:
        module.add(SCmpLgU32(src0=sgpr(argTypeRawSgpr), src1=0, comment="ArgType != 0: skip"))
    else:
        module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("ArgType"), src1=hex(0xff), comment="ArgType != 0: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
    module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="GSU"))
    module.add(SCmpGtU32(src0=sgpr(sTmp), src1=1, comment="GSU > 1 (partial sums): skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))


def _plan(module, kernel, ids, sBase, sCols, t, done, lddReady=None):
    """sBase = the 64-bit address of the line to touch in the tile's first column, t + 1 = LDD bytes, sCols = the
    tile's columns (< 1 past N). Branches to done when no column has a line to touch. ids: WorkGroup0/1/2 operands, not
    in t..t+3. t: 4 temporary SGPRs, t even. lddReady(module): code to add as soon as t + 1 holds the LDD bytes (a VALU
    whose latency the rest hides)."""
    wg0, wg1, wg2 = ids
    shift = int(log2(bpe(kernel)))
    mt0, mt1, nt = kernel["MacroTile0"], kernel["MacroTile1"], kernel["NumThreads"]
    # A shift leaves SCC = (result != 0).
    module.add(SLShiftRightB32(dst=sgpr(t), shiftHex=31 - shift, src=sgpr("SizesFree+0"),
                               comment="M * bpe >= 2^31: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
    # The SADDR form adds the VGPR offset as a signed 32-bit value: a pass of NumThreads columns stays below 2^31.
    module.add(SLShiftRightB32(dst=sgpr(t), shiftHex=31 - shift - int(log2(nt)), src=sgpr("StridesD+0"),
                               comment="%u columns of LDD >= 2^31 bytes: skip" % nt))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
    module.add(SLShiftLeftB32(dst=sgpr(t + 1), shiftHex=shift, src=sgpr("StridesD+0"), comment="LDD bytes"))
    if lddReady is not None:
        lddReady(module)
    # The tile's column segment: rows [r0, r0 + rows), R = rows * bpe bytes, ending E = r0 * bpe + R bytes into
    # the 256 B aligned column. Signed: a work-group past M has no rows.
    module.add(SMulI32(dst=sgpr(t + 2), src0=wg0, src1=mt0, comment="r0 = WorkGroup0 * MT0"))
    module.add(SSubI32(dst=sgpr(t + 3), src0=sgpr("SizesFree+0"), src1=sgpr(t + 2), comment="rows left"))
    module.add(SMinI32(dst=sgpr(t + 3), src0=sgpr(t + 3), src1=mt0, comment="rows of the tile"))
    module.add(SCmpLtI32(src0=sgpr(t + 3), src1=ceil(TOUCH_BYTES / bpe(kernel)), comment="R < 4: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
    module.add(SLShiftLeftB32(dst=sgpr(t + 3), shiftHex=shift, src=sgpr(t + 3), comment="R"))
    module.add(SLShiftLeftB32(dst=sgpr(t + 2), shiftHex=shift, src=sgpr(t + 2), comment="r0 bytes"))
    module.add(SAddU32(dst=sgpr(t + 2), src0=sgpr(t + 2), src1=sgpr(t + 3), comment="E"))
    module.add(SAndB32(dst=sgpr(t), src0=sgpr(t + 2), src1=hex(LINE - 1), comment="E & 255"))
    module.add(SSubU32(dst=sgpr(t), src0=sgpr(t), src1=TOUCH_BYTES))
    module.add(SSubU32(dst=sgpr(t + 3), src0=sgpr(t + 3), src1=TOUCH_BYTES))
    module.add(SCmpGtU32(src0=sgpr(t), src1=sgpr(t + 3),
                         comment="not 4 <= E & 255 <= R: no line starts in the segment and stays open"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
    module.add(SAndB32(dst=sgpr(t + 2), src0=sgpr(t + 2), src1=hex(0xffffffff ^ (LINE - 1)), comment="T = E & ~255"))
    # Columns [WorkGroup1 * MT1, + cols). Signed: a work-group past N has none, and its lane masks are 0.
    module.add(SMulI32(dst=sgpr(t + 3), src0=wg1, src1=mt1, comment="first column"))
    module.add(SSubI32(dst=sgpr(sCols), src0=sgpr("SizesFree+1"), src1=sgpr(t + 3), comment="columns left"))
    module.add(SMinI32(dst=sgpr(sCols), src0=sgpr(sCols), src1=mt1, comment="columns of the tile"))
    # 64-bit base = D + WorkGroup2 * strideD2 * bpe + WorkGroup1 * MT1 * LDD * bpe + T
    module.add(SMulHIU32(dst=sgpr(sBase + 1), src0=sgpr(t + 3), src1=sgpr(t + 1)))
    module.add(SMulI32(dst=sgpr(sBase), src0=sgpr(t + 3), src1=sgpr(t + 1), comment="first column * LDD bytes"))
    module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr(t + 2)))
    module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=0, comment="+ T"))
    module.add(SMulHIU32(dst=sgpr(t + 3), src0=wg2, src1=sgpr("StridesD+1")))
    module.add(SMulI32(dst=sgpr(t + 2), src0=wg2, src1=sgpr("StridesD+1"), comment="batch * strideD2"))
    module.add(SLShiftLeftB64(dst=sgpr(t + 2, 2), shiftHex=shift, src=sgpr(t + 2, 2), comment="batch bytes"))
    module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr(t + 2)))
    module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=sgpr(t + 3), comment="+ batch"))
    module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr("AddressD+0")))
    module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=sgpr("AddressD+1"), comment="+ D"))
    module.add(SOrB32(dst=sgpr(t), src0=sgpr(sBase), src1=sgpr(t + 1)))
    module.add(SAndB32(dst=sgpr(t), src0=sgpr(t), src1=hex(LINE - 1),
                       comment="D or LDD * bpe not 256 B aligned: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))


def _waveColumn(module, kernel, sDst):
    """sDst = the tile column of lane 0 of this wave (Serial of lane 0; WaveIdx is not kept everywhere)."""
    module.add(VReadfirstlaneB32(dst=sgpr(sDst), src=vgpr("Serial"), comment="serial of the first lane"))
    module.add(SAndB32(dst=sgpr(sDst), src0=sgpr(sDst), src1=hex(0xffffffff ^ (kernel["WavefrontSize"] - 1)),
                       comment="column of lane 0 of the wave"))


def _laneMask(module, kernel, sMask, sCols, sWaveCol, pair, p):
    """sMask = the lanes of this wave with a column in pass p: 2^n - 1, n = clamp(cols - p * NumThreads -
    wave column, 0, wave size). pair: 2 temporary SGPRs, even."""
    module.add(SSubI32(dst=sgpr(sMask), src0=sgpr(sCols), src1=sgpr(sWaveCol),
                       comment="columns from lane 0 of the wave"))
    if p:
        module.add(SSubI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=p * kernel["NumThreads"], comment="in pass %u" % p))
    module.add(SMaxI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=0))
    module.add(SMinI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=kernel["WavefrontSize"]))
    # 64-bit: n may be the wave size.
    module.add(SLShiftLeftB64(dst=sgpr(pair, 2), shiftHex=sgpr(sMask), src=1))
    module.add(SSubU32(dst=sgpr(sMask), src0=sgpr(pair), src1=1, comment="lanes that touch, pass %u" % p))


def _offsets(module, vOff, vZero, sLdd):
    """vOff = Serial * LDD bytes, the lane's column; vZero = 0, written last."""
    module.add(VMulLOU32(dst=vgpr(vOff), src0=vgpr("Serial"), src1=sgpr(sLdd), comment="column * LDD bytes"))
    module.add(VMovB32(dst=vgpr(vZero), src=0, comment="add 0"))


def _oddWaveMask(module, kernel, sMask, sCols, sWaveCol, pair, c):
    """oddWaveColumns c: sWaveCol = the first column of the wave, j * c for wave 2j + 1; sMask = the lanes with a
    column, 2^n - 1, n = clamp(cols - sWaveCol, 0, c), 0 for an even wave. pair: 2 temporary SGPRs, even."""
    ws = kernel["WavefrontSize"]
    module.add(VReadfirstlaneB32(dst=sgpr(sWaveCol), src=vgpr("Serial"), comment="serial of the first lane"))
    module.add(SLShiftRightB32(dst=sgpr(sWaveCol), shiftHex=int(log2(ws)), src=sgpr(sWaveCol), comment="wave"))
    module.add(SAndB32(dst=sgpr(pair), src0=sgpr(sWaveCol), src1=1, comment="odd wave"))
    module.add(SLShiftRightB32(dst=sgpr(sWaveCol), shiftHex=1, src=sgpr(sWaveCol)))
    module.add(SMulI32(dst=sgpr(sWaveCol), src0=sgpr(sWaveCol), src1=c, comment="first column of the wave"))
    module.add(SSubI32(dst=sgpr(sMask), src0=sgpr(sCols), src1=sgpr(sWaveCol), comment="columns from it"))
    module.add(SMaxI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=0))
    module.add(SMinI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=c))
    module.add(SCmpEQU32(src0=sgpr(pair), src1=0))
    module.add(SCSelectB32(dst=sgpr(sMask), src0=0, src1=sgpr(sMask), comment="an even wave touches nothing"))
    # 64-bit: n may be the wave size.
    module.add(SLShiftLeftB64(dst=sgpr(pair, 2), shiftHex=sgpr(sMask), src=1))
    module.add(SSubU32(dst=sgpr(sMask), src0=sgpr(pair), src1=1, comment="lanes that touch, pass 0"))


def _oddWaveOffsets(module, kernel, vOff, vZero, sLdd, sWaveCol):
    """oddWaveColumns: vOff = (the wave's first column + lane) * LDD bytes; vZero = 0, written last."""
    module.add(VAndB32(dst=vgpr(vOff), src0=kernel["WavefrontSize"] - 1, src1=vgpr("Serial"), comment="lane"))
    module.add(VAddU32(dst=vgpr(vOff), src0=sgpr(sWaveCol), src1=vgpr(vOff), comment="column"))
    module.add(VMulLOU32(dst=vgpr(vOff), src0=vgpr(vOff), src1=sgpr(sLdd), comment="column * LDD bytes"))
    module.add(VMovB32(dst=vgpr(vZero), src=0, comment="add 0"))


def _atomic(module, sBase, sMask, vOff, vZero, p):
    module.add(SMovB32(dst=EXEC(), src=sgpr(sMask), comment="lanes that touch, pass %u" % p))
    module.add(GlobalAtomicAddU32SaddrNoRet(vgpr(vOff), vgpr(vZero), sgpr(sBase, 2),
                                            GLOBALModifiers(scope=CacheScope.SCOPE_SE),
                                            comment="+0: GL2 owns the line before the stores"))


def _nextPass(module, sBase, sStep):
    module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr(sStep)))
    module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=0, comment="next pass"))


def _touch(module, kernel, state, sTmp):
    """The touch with the masks and the column offsets of the state: one global_atomic_add_u32 of 0 per pass, then all
    lanes on again. Advances state.base."""
    if len(state.masks) > 1:
        module.add(SLShiftLeftB32(dst=sgpr(sTmp), shiftHex=int(log2(bpe(kernel))), src=sgpr("StridesD+0"),
                                  comment="LDD bytes"))
        module.add(SMulI32(dst=sgpr(sTmp), src0=sgpr(sTmp), src1=kernel["NumThreads"], comment="bytes per pass"))
    for p, m in enumerate(state.masks):
        if p:
            _nextPass(module, state.base, sTmp)
        _atomic(module, state.base, m, state.vOff, state.vZero, p)
    module.add(SMovB32(dst=EXEC(), src=-1, comment="all lanes"))


class LoopState:
    """The SGPRs and VGPRs that carry the decision from the prologue to the hooks, and the touch blocks to place."""

    def __init__(self, writer, kernel):
        self.base = writer.sgprPool.checkOutAligned(2, 2, tag="PrefetchGL2Write base", preventOverflow=False)
        self.masks = [writer.sgprPool.checkOut(1, tag="PrefetchGL2Write lanes", preventOverflow=False)
                      for _ in range(numPasses(kernel))]
        self.trigger = writer.sgprPool.checkOut(1, tag="PrefetchGL2Write trigger", preventOverflow=False) \
            if kernel["SuppressNoLoadLoop"] else None
        # The lanes' column offsets and the zero, set by the decide, read by the touches.
        self.vOff = writer.vgprPool.checkOut(1, "PrefetchGL2Write offset")
        self.vZero = writer.vgprPool.checkOut(1, "PrefetchGL2Write zero")
        # SuppressNoLoadLoop=1: the touch blocks of the hooks, ahead of the loop (blocks).
        self.blockSpace = Module("PrefetchGL2Write touch blocks")
        # pgr1LoopDecide: the label behind the no-load loop's touch, which openLoop's test for one K-tile jumps to.
        self.pastTouch = Label(writer.labels.getNameInc("PGLW_Touched"), "") if pgr1LoopDecide(writer, kernel) else None

    def release(self, writer):
        writer.sgprPool.checkIn(self.base)
        for m in self.masks:
            writer.sgprPool.checkIn(m)
        if self.trigger is not None:
            writer.sgprPool.checkIn(self.trigger)
        writer.vgprPool.checkIn(self.vZero)
        writer.vgprPool.checkIn(self.vOff)


def init(kernel, state):
    """PrefetchGlobalRead 2, ahead of the prologue's branch for one K-tile, whose path does not decide unless it
    touches: the values that tell a hook on its way not to touch."""
    module = Module("PrefetchGL2Write init")
    if state.trigger is not None:
        module.add(SMovB32(dst=sgpr(state.trigger), src=-1, comment="PrefetchGL2Write: no touch"))
    elif not oneTileTest(kernel):
        module.add(SMovB32(dst=sgpr(state.masks[0]), src=0, comment="PrefetchGL2Write: no touch"))
    return module


def decide(writer, kernel, state, where):
    """Right behind the prologue's last tensor load, where the wait for the first K-tile hides it (where: DECIDE_*):
    state.base, state.vOff / vZero, state.masks (masks[0] 0: no touch) and with SuppressNoLoadLoop state.trigger (-1:
    no touch; set by init for PrefetchGlobalRead 2). DECIDE_ONE_TILE touches as well, in line."""
    module = Module("PrefetchGL2Write decide")
    module.addComment1("PrefetchGL2Write: the D lines this work-group starts and does not fill (%s)" % where)
    odd = oddWaveColumns(kernel)
    done = Label(writer.labels.getNameInc("PGLW_Decided"), "")
    module.add(SMovB32(dst=sgpr(state.masks[0]), src=0, comment="no touch"))
    if state.trigger is not None and where == DECIDE_PGR1:
        module.add(SMovB32(dst=sgpr(state.trigger), src=-1, comment="no touch"))
    with writer.allocTmpSgpr(4, alignment=2, tag="PrefetchGL2Write decide") as tmp:
        t = tmp.idx
        if lastRowOnly(kernel):
            _skipFullLastLine(module, kernel, t, done)
        if kernel["ClusterDim"] == [1, 1]:
            module.add(SMulI32(dst=sgpr(t), src0=sgpr("SizesFree+1"), src1=sgpr("SizesFree+2"), comment="columns of D"))
            module.add(SCmpGtU32(src0=sgpr(t), src1=MAX_COLUMNS))
            module.add(SCBranchSCC1(labelName=done.getLabelName(), comment="too many: no touch in the launch"))
        _skipUnlessPlainStore(module, writer, kernel, t, done)
        # n >= 2 on the other two paths.
        if where in (DECIDE_ONE_TILE, DECIDE_PGR1) and writer.states.pglwEntry:
            # With a tail loop one K-tile can also mean DepthU < K < 2 * DepthU.
            module.add(SCmpLeU32(src0=sgpr("SizesSum+0"), src1=kernel["DepthU"],
                                 comment="K <= DepthU: touched at entry"))
            module.add(SCBranchSCC1(labelName=done.getLabelName()))
        if not writer.preloadedArgs(("AddressD", 2), ("StridesD", 2)):
            # Without shadow init the kernel itself waits for them behind the loop (globalWriteWorkGroupInit).
            module.add(SWaitCnt(kmcnt=0, comment="AddressD, StridesD"))
        with writer.allocTmpSgpr(1, tag="PrefetchGL2Write columns") as cols:
            _plan(module, kernel, [sgpr("WorkGroup%u" % i) for i in range(3)], state.base, cols.idx, t, done)
            if odd is None:
                _waveColumn(module, kernel, t)
                for p, m in enumerate(state.masks):
                    _laneMask(module, kernel, m, cols.idx, t, t + 2, p)
            else:
                _oddWaveMask(module, kernel, state.masks[0], cols.idx, t, t + 2, odd)
        # The lanes' column offsets (t + 1: LDD bytes, from _plan; t: the wave's first column of the odd waves).
        if odd is None:
            _offsets(module, state.vOff, state.vZero, t + 1)
        else:
            _oddWaveOffsets(module, kernel, state.vOff, state.vZero, t + 1, t)
        if state.trigger is not None:
            module.add(SCmpEQU32(src0=sgpr(state.masks[0]), src1=0, comment="no lane of the wave touches"))
            module.add(SCBranchSCC1(labelName=done.getLabelName()))
            module.add(SSubU32(dst=sgpr(t), src0=writer.loopCounter(kernel, writer.states.unrollIdx), src1=1))
            module.add(SMinU32(dst=sgpr(state.trigger), src0=sgpr(t), src1=kernel["PrefetchGlobalRead"],
                               comment="trigger: the decremented counter after the last load (n = 1: 0, never met)"))
        if where == DECIDE_ONE_TILE:
            # Its only K-tile is loaded: the touch, in line.
            module.add(SCmpEQU32(src0=sgpr(state.masks[0]), src1=0, comment="no lane of the wave touches"))
            module.add(SCBranchSCC1(labelName=done.getLabelName()))
            _touch(module, kernel, state, t)
    module.add(done)
    return module


def blocks(writer, state):
    """SuppressNoLoadLoop=1, ahead of the loop and behind the prologue's waits: a branch over the place of the hooks'
    touch blocks. A block behind the loop's back edge would make the label it returns to look like the head of a loop
    to StinkyTofu (a later branch targets it); one ahead of the prologue's waits would merge the joins they sit at."""
    module = Module("PrefetchGL2Write touch blocks")
    over = Label(writer.labels.getNameInc("PGLW_BlocksEnd"), "")
    module.add(SBranch(labelName=over.getLabelName(), comment="PrefetchGL2Write: over the touch blocks"))
    module.add(state.blockSpace)
    module.add(over)
    return module


def loopCopyHook(writer, kernel, state):
    """SuppressNoLoadLoop=1, at the end of a copy of the unroll loop, behind its exit test: compare the decremented
    counter with the trigger, branch to a touch block (state.blockSpace), which branches back."""
    module = Module("PrefetchGL2Write hook")
    go = Label(writer.labels.getNameInc("PGLW_Touch"), "")
    ret = Label(writer.labels.getNameInc("PGLW_Touched"), "")
    module.add(SCmpEQU32(src0=writer.loopCounter(kernel, writer.states.unrollIdx), src1=sgpr(state.trigger),
                         comment="trigger?"))
    module.add(SCBranchSCC1(labelName=go.getLabelName(), comment="PrefetchGL2Write: after the last load"))
    module.add(ret)
    block = Module("PrefetchGL2Write touch")
    block.addComment1("PrefetchGL2Write: touch (after the last load)")
    block.add(go)
    with writer.allocTmpSgpr(1, tag="PrefetchGL2Write touch") as tmp:
        _touch(block, kernel, state, tmp.idx)
    block.add(SBranch(labelName=ret.getLabelName(), comment="back"))
    state.blockSpace.add(block)
    return module


def loopEndHook(writer, kernel, state):
    """SuppressNoLoadLoop=0: right after label_LoopEndL, in line, so that a wave that touches takes no branch."""
    module = Module("PrefetchGL2Write touch in line")
    skip = state.pastTouch or Label(writer.labels.getNameInc("PGLW_Touched"), "")
    module.addComment1("PrefetchGL2Write: touch (end of the loads)")
    module.add(SCmpEQU32(src0=sgpr(state.masks[0]), src1=0, comment="no lane of the wave touches"))
    module.add(SCBranchSCC1(labelName=skip.getLabelName()))
    with writer.allocTmpSgpr(1, tag="PrefetchGL2Write touch") as tmp:
        _touch(module, kernel, state, tmp.idx)
    module.add(skip)
    return module


def entryReady(writer, kernel, cVgprBase):
    """Whether the block at entry can be emitted: preloaded operands, the C VGPRs from cVgprBase and the SGPRs."""
    c = writer.states.c
    return GL2EntryPrefetch.idsFinalAtEntry(kernel) \
        and writer.preloadedArgs(("SizesFree", 2), ("SizesSum", 1), ("AddressD", 2), ("StridesD", 2)) \
        and c.startVgprValu + c.numVgprValu >= cVgprBase + NUM_VGPRS and writer.tmpSgprFits(NUM_ENTRY_SGPRS, 2)


def entryWaves(kernel):
    """Waves with a column of the tile in some pass: the first ceil(min(MacroTile1, NumThreads) / wave size)."""
    return ceil(min(kernel["MacroTile1"], kernel["NumThreads"]) / kernel["WavefrontSize"])


def entryLineGroup(kernel):
    """With D and LDD * bpe 256 B aligned and MacroTile0 * bpe = s < 256 dividing 256, only the first of every 256 / s
    work-groups along M starts a line (its column segments start at a multiple of 256 B); else 1 (any may)."""
    s = kernel["MacroTile0"] * bpe(kernel)
    return LINE // s if s < LINE and LINE % s == 0 else 1


def entryBranch(kernel, block, sTmp):
    """In line at entry: only the waves that can touch branch to the block (entryBlock), which returns behind the
    branch; the others fall through, without a branch. Can touch: K <= DepthU, a wave with a column of the tile
    (WaveIdx < entryWaves), D and LDD * bpe 256 B aligned and, for entryLineGroup k > 1, wg_x % k == 0 (the cluster's x
    is a multiple of k by the cluster rule, so wg_x % k == WorkGroup0 % k for a launch of the compile-time shape), with
    lastRowOnly a tile of fewer than MacroTile0 rows. The block tests all of it but K and the wave again. A lastRowOnly
    launch that touches nothing branches over the test first (_skipFullLastLine). sTmp: 3 SGPRs, dead here; WaveIdx is
    set ahead of it."""
    module = Module("PrefetchGL2Write entry branch")
    s0, s1 = sgpr(sTmp), sgpr(sTmp + 1)
    if lastRowOnly(kernel):
        _skipFullLastLine(module, kernel, sTmp, block["ret"])
    module.add(SCmpGtU32(src0=sgpr("SizesSum+0"), src1=kernel["DepthU"], comment="PrefetchGL2Write: K > DepthU"))
    module.add(SCSelectB32(dst=s0, src0=1, src1=0))
    waves = entryWaves(kernel)
    if waves < kernel["NumThreads"] // kernel["WavefrontSize"]:
        if waves == 1:
            module.add(SOrB32(dst=s0, src0=s0, src1=sgpr("WaveIdx"), comment="no column in a wave but 0"))
        else:
            module.add(SCmpGeU32(src0=sgpr("WaveIdx"), src1=waves, comment="no column in the wave"))
            module.add(SCSelectB32(dst=s1, src0=1, src1=0))
            module.add(SOrB32(dst=s0, src0=s0, src1=s1))
    if lastRowOnly(kernel):
        mt0 = kernel["MacroTile0"]
        wg0 = GL2EntryPrefetch.entryWorkGroup(module, kernel, 0, sTmp + 1, sTmp + 2)
        module.add(SMulI32(dst=s1, src0=wg0, src1=mt0, comment="r0"))
        module.add(SSubI32(dst=s1, src0=sgpr("SizesFree+0"), src1=s1, comment="rows left"))
        module.add(SCmpGeI32(src0=s1, src1=mt0, comment="a full tile: its column segments are whole lines"))
        module.add(SCSelectB32(dst=s1, src0=1, src1=0))
        module.add(SOrB32(dst=s0, src0=s0, src1=s1))
    k = entryLineGroup(kernel)
    if k > 1:
        module.add(SAndB32(dst=s1, src0="ttmp6", src1=k - 1,
                           comment="wg_x %% %u: not the first work-group of a line" % k))
        module.add(SOrB32(dst=s0, src0=s0, src1=s1))
    module.add(SLShiftLeftB32(dst=s1, shiftHex=int(log2(bpe(kernel))), src=sgpr("StridesD+0")))
    module.add(SOrB32(dst=s1, src0=s1, src1=sgpr("AddressD+0")))
    module.add(SAndB32(dst=s1, src0=s1, src1=hex(LINE - 1), comment="D or LDD * bpe not 256 B aligned"))
    # SCC = (s0 != 0): no touch.
    module.add(SOrB32(dst=s0, src0=s0, src1=s1))
    module.add(SCBranchSCC0(labelName=block["go"].getLabelName(), comment="touch at entry"))
    module.add(block["ret"])
    return module


def _skipUnlessClusterShape(module, kernel, clusterIdSgpr, sTmp, done):
    """Branch to done unless the launch has clusters of the compile-time ClusterDim, the layout the ids at entry
    assume. Other ids could name another work-group's dword, which a GL2 without its stores may write back."""
    cx, cy = kernel["ClusterDim"][0], kernel["ClusterDim"][1]
    module.add(SCmpEQU32(src0=sgpr(clusterIdSgpr), src1=0, comment="launched without clusters: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
    module.add(SBfeU32(dst=sgpr(sTmp), src0="ttmp6", src1=hex((12 << 16) | 12), comment="nwg_z, nwg_y, nwg_x - 1"))
    module.add(SCmpLgU32(src0=sgpr(sTmp), src1=hex(((cy - 1) << 4) | (cx - 1)),
                         comment="clusters of another shape: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))


def entryBlock(writer, kernel, argTypeRawSgpr, clusterIdSgpr, cVgprBase):
    """The touch at entry: ids from ttmp (WorkGroup0/1/2 hold nothing before the remap writes them), VGPRs
    cVgprBase.., NUM_ENTRY_SGPRS allocated SGPRs. Returns {"go", "ret", "module"}: the module goes behind an
    instruction that never falls through, and branches to ret."""
    go = Label(writer.labels.getNameInc("PGLW_Entry"), "")
    ret = Label(writer.labels.getNameInc("PGLW_EntryDone"), "")
    module = Module("PrefetchGL2Write entry")
    module.addComment1("PrefetchGL2Write: touch at entry (K <= DepthU), reached by branch only")
    module.add(go)
    vOff, vZero = cVgprBase, cVgprBase + 1
    with writer.allocTmpSgpr(NUM_ENTRY_SGPRS, alignment=2, tag="PrefetchGL2Write entry") as tmp:
        base, t, cols, mask = tmp.idx, tmp.idx + 2, tmp.idx + 6, tmp.idx + 7
        _skipUnlessPlainStore(module, writer, kernel, t, ret, argTypeRawSgpr=argTypeRawSgpr)
        _skipUnlessClusterShape(module, kernel, clusterIdSgpr, t, ret)
        wg0 = GL2EntryPrefetch.entryWorkGroup(module, kernel, 0, "WorkGroup0", t)
        if kernel["ClusterDim"][1] == 1:
            module.add(SAndB32(dst=sgpr("WorkGroup1"), src0=hex(0xffff), src1="ttmp7",
                               comment="WorkGroup1 = cluster_y"))
            wg1 = sgpr("WorkGroup1")
        else:
            wg1 = GL2EntryPrefetch.entryWorkGroup(module, kernel, 1, "WorkGroup1", "WorkGroup2")
        module.add(SLShiftRightB32(dst=sgpr("WorkGroup2"), shiftHex=16, src="ttmp7", comment="WorkGroup2 = cluster_z"))
        # The lanes' column offsets as soon as the LDD bytes are known: the SALU of the plan hides the multiply.
        _plan(module, kernel, (wg0, wg1, sgpr("WorkGroup2")), base, cols, t, ret,
              lddReady=lambda m: _offsets(m, vOff, vZero, t + 1))
        if numPasses(kernel) > 1:
            module.add(SMulI32(dst=sgpr(t + 1), src0=sgpr(t + 1), src1=kernel["NumThreads"], comment="bytes per pass"))
        # WaveIdx is set ahead of the block: the column of lane 0 of the wave without a VALU round trip.
        module.add(SLShiftLeftB32(dst=sgpr(t), shiftHex=int(log2(kernel["WavefrontSize"])), src=sgpr("WaveIdx"),
                                  comment="column of lane 0 of the wave"))
        for p in range(numPasses(kernel)):
            if p:
                _nextPass(module, base, t + 1)
            _laneMask(module, kernel, mask, cols, t, t + 2, p)
            _atomic(module, base, mask, vOff, vZero, p)
        module.add(SMovB32(dst=EXEC(), src=-1, comment="all lanes"))
    module.add(SBranch(labelName=ret.getLabelName(), comment="back"))
    return {"go": go, "ret": ret, "module": module}
