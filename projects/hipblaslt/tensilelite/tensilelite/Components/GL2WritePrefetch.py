# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PrefetchGL2Write: before a work-group stores D, it touches the 256 B lines of D that it starts and does not fill.

-1 (auto, the default) turns it on in the kernels that support it (rejectReason); 0 is off; 1 rejects the others. A
gfx1250 kernel name carries PGLW1 when it is on (Naming.py).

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

A work-group of a persistent kernel touches in its last tile only: nobody waits for the stores of the others.

Except at entry a wave decides in the prologue, right behind its last tensor load there, where the wait for the first
K-tile hides the work (decide). Up to the touch it keeps one SGPR: whether it touches or, with SuppressNoLoadLoop=1, the
trigger. The touch computes the lanes, the offsets and the address itself, in registers that are free there. The
decide takes two temporary SGPRs and the touch three: kernels with scales have few left.

Skipped at run time for ArgType != 0, GSU > 1 (the work-group stores partial sums), D or LDD * bpe not 256 B aligned,
M * bpe of 2^31 or more, LDD * bpe * NumThreads of 2^31 or more, at entry for a launch without clusters of the
compile-time ClusterDim, in a kernel that is neither persistent nor has clusters for a launch of more than MAX_COLUMNS
columns of D, and in a persistent kernel for a tile that another work-group started, a parallel reduction and a tile
that pads the cluster.
"""

from contextlib import contextmanager
from math import ceil, log2

from rocisa.code import Label, Module
from rocisa.container import EXEC, GLOBALModifiers, sgpr, vgpr
from rocisa.enum import CacheScope
from rocisa.instruction import GlobalAtomicAddU32SaddrNoRet, SAddCU32, SAddU32, SAndB32, SBfeU32, SBitcmp1B32, \
    SBranch, SCBranchSCC0, SCBranchSCC1, SCSelectB32, SCmpEQU32, SCmpEQU64, SCmpGeI32, SCmpGeU32, SCmpGtU32, \
    SCmpLeI32, SCmpLeU32, SCmpLgU32, SCmpLtU32, SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SMinI32, SMinU32, \
    SMovB32, SMulHIU32, SMulI32, SOrB32, SSubI32, SSubU32, SWaitCnt, VAndB32, VCmpLtI32, VLShiftRightB32, VMadU32U24, \
    VMovB32, VMulLOU32, VReadfirstlaneB32

from ..Common import persistentSpatialCluster
from ..Component import Component
from ..ExecutionPolicy import hasStaticAssignment, isPersistent, isStreamK
from . import GL2EntryPrefetch

# PrefetchGL2Write=-1, an input only: resolve() turns it into 1 or 0 per kernel (autoRule).
AUTO = -1
LINE = 256
# Bytes of the touched dword, which must be the work-group's own.
TOUCH_BYTES = 4
# Columns of D (N * batches) up to which a kernel without clusters touches. Only the last stores of a launch are waited
# for, so in a launch of many columns the touches mostly add HBM traffic. Measured: slower from about this many columns
# on, while kernels with clusters still gain with four times as many. Not for persistent kernels, which touch in the
# last tiles only.
MAX_COLUMNS = 1 << 16
# TemporalHintD of the stores that are non-temporal in GL2: NT, NT_RT, NT_HT, NT_WB.
NT_IN_GL2 = (1, 4, 6, 7)
# SGPRs of the block at entry: the 64-bit address and 3 temporaries.
NUM_ENTRY_SGPRS = 5
# VGPRs of a touch: the column offsets and the zero.
NUM_VGPRS = 2
# Where the work-group decides (decide): on the prologue's path that loads the second K-tile of PrefetchGlobalRead 2
# (n >= 2), on its path of one K-tile (which touches as well), behind the K-tile of PrefetchGlobalRead 1 (any n) or, for
# pgr1LoopDecide, on the path into the unroll loop (n >= 2).
DECIDE_PGR2, DECIDE_ONE_TILE, DECIDE_PGR1, DECIDE_PGR1_LOOP = "PGR2", "one K-tile", "PGR1", "PGR1, n >= 2"


def bpe(kernel):
    return int(kernel["ProblemType"]["DestDataType"].numBytes())


def numPasses(kernel):
    """Passes of NumThreads columns that cover the MacroTile1 columns of a tile."""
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
    if isPersistent(state) and (not hasStaticAssignment(state) or state.get("StreamKAtomic")
                                or state.get("ReuseAcrossPersistent")):
        return "PrefetchGL2Write requires a static work assignment of a persistent kernel, without StreamKAtomic and " \
               "ReuseAcrossPersistent"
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
    """PrefetchGL2Write=-1 generates the touches in every kernel that supports them (rejectReason)."""
    return rejectReason(state, isa) is None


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
    """In a lastRowOnly kernel: branch to done when (M * bpe) & 255 < 4, as then no work-group of the launch touches
    (the last tile along M starts at a multiple of 256 B and ends at M * bpe)."""
    # The mask keeps the bits of M that make (M * bpe) & 255 at least TOUCH_BYTES; s_and leaves SCC = (result != 0).
    module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("SizesFree+0"), src1=(LINE - TOUCH_BYTES) // bpe(kernel),
                       comment="PrefetchGL2Write: (M * bpe) & 255 >= 4"))
    module.add(SCBranchSCC0(labelName=done.getLabelName(),
                            comment="the last D line is full or holds fewer than 4 bytes: no touch in the launch"))


def _skipUnlessPlainStore(module, writer, kernel, sTmp, done, argTypeRawSgpr=None):
    """Branch to done unless the work-group stores its tile of the GEMM's D: ArgType 0 and GSU 1; a tile of a persistent
    kernel has to be its own to store. argTypeRawSgpr: the raw ArgType, at entry."""
    if argTypeRawSgpr is not None:
        module.add(SCmpLgU32(src0=sgpr(argTypeRawSgpr), src1=0, comment="ArgType != 0: skip"))
    else:
        module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("ArgType"), src1=hex(0xff), comment="ArgType != 0: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
    if kernel["GlobalSplitU"] != 0:
        module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="GSU"))
        module.add(SCmpGtU32(src0=sgpr(sTmp), src1=1, comment="GSU > 1 (partial sums): skip"))
        module.add(SCBranchSCC1(labelName=done.getLabelName()))
    if isPersistent(kernel) and persistentSpatialCluster(kernel):
        module.add(SCmpLgU32(src0=sgpr("PersistentPhantomTile"), src1=0, comment="pads the cluster, no store: skip"))
        module.add(SCBranchSCC1(labelName=done.getLabelName()))
    if isStreamK(kernel):
        # The work-group that starts a tile stores it; the others leave their part of the sum in the workspace.
        module.add(SCmpLgU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does not start the tile: skip"))
        module.add(SCBranchSCC1(labelName=done.getLabelName()))
        module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=0,
                             comment="parallel reduction (D is a workspace): skip"))
        module.add(SCBranchSCC1(labelName=done.getLabelName()))


def _tileEnd(module, kernel, wg0, dst):
    """dst = E, the end of the tile's column segments [A, E) in bytes from the top of a column."""
    module.add(SMulI32(dst=sgpr(dst), src0=wg0, src1=kernel["MacroTile0"], comment="r0 = WorkGroup0 * MT0"))
    module.add(SAddU32(dst=sgpr(dst), src0=sgpr(dst), src1=kernel["MacroTile0"]))
    module.add(SMinU32(dst=sgpr(dst), src0=sgpr(dst), src1=sgpr("SizesFree+0"), comment="end of the rows"))
    module.add(SLShiftLeftB32(dst=sgpr(dst), shiftHex=int(log2(bpe(kernel))), src=sgpr(dst), comment="E"))


def _lineStart(module, s):
    """s: E in, T = E & ~255 out, where the line to touch starts in a column."""
    module.add(SAndB32(dst=sgpr(s), src0=sgpr(s), src1=hex(0xffffffff ^ (LINE - 1)), comment="T = E & ~255"))


def _skipWithoutLine(module, kernel, wg0, t, done):
    """Branches to done unless the tile starts a line and leaves it open, for M * bpe < 2^31. t, t + 1: temporary SGPRs,
    t + 1 = T on the way out. wg0: the WorkGroup0 operand, not in t or t + 1."""
    _tileEnd(module, kernel, wg0, t + 1)
    module.add(SAndB32(dst=sgpr(t), src0=sgpr(t + 1), src1=LINE - TOUCH_BYTES, comment="E & 255 < 4: skip"))
    module.add(SCBranchSCC0(labelName=done.getLabelName()))
    _lineStart(module, t + 1)
    module.add(SMulI32(dst=sgpr(t), src0=wg0, src1=kernel["MacroTile0"] * bpe(kernel), comment="A"))
    module.add(SCmpLtU32(src0=sgpr(t + 1), src1=sgpr(t),
                         comment="T < A: another work-group starts the line, or the tile is past M"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))


def _skipLongOffsets(module, kernel, t, done):
    """Branches to done for offsets of 2^31 bytes or more. t: a temporary SGPR."""
    shift = int(log2(bpe(kernel)))
    # A shift leaves SCC = (result != 0).
    module.add(SLShiftRightB32(dst=sgpr(t), shiftHex=31 - shift, src=sgpr("SizesFree+0"),
                               comment="M * bpe >= 2^31: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
    # The SADDR form adds the VGPR offset as a signed 32-bit value: a pass of NumThreads columns stays below 2^31.
    module.add(SLShiftRightB32(dst=sgpr(t), shiftHex=31 - shift - int(log2(kernel["NumThreads"])),
                               src=sgpr("StridesD+0"),
                               comment="%u columns of LDD >= 2^31 bytes: skip" % kernel["NumThreads"]))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))


def _lddBytes(module, kernel, dst):
    module.add(SLShiftLeftB32(dst=sgpr(dst), shiftHex=int(log2(bpe(kernel))), src=sgpr("StridesD+0"),
                              comment="LDD bytes"))


def _skipUnaligned(module, kernel, low, t, done):
    """Branch to done unless D and LDD * bpe are multiples of 256. low: the low word of an address in the batch's D that
    is a multiple of 256 bytes and of LDD away from its start. t: a temporary SGPR."""
    _lddBytes(module, kernel, t)
    module.add(SOrB32(dst=sgpr(t), src0=sgpr(t), src1=low))
    module.add(SAndB32(dst=sgpr(t), src0=sgpr(t), src1=hex(LINE - 1),
                       comment="D or LDD * bpe not 256 B aligned: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))


def _columns(module, kernel, wg1, dst):
    """dst = the columns of the tile. Signed: a work-group past N has none."""
    mt1 = kernel["MacroTile1"]
    module.add(SMulI32(dst=sgpr(dst), src0=wg1, src1=mt1, comment="first column"))
    module.add(SSubI32(dst=sgpr(dst), src0=sgpr("SizesFree+1"), src1=sgpr(dst), comment="columns left"))
    module.add(SMinI32(dst=sgpr(dst), src0=sgpr(dst), src1=mt1, comment="columns of the tile"))


def _address(module, kernel, wg1, wg2, sBase, t):
    """sBase = D + (WorkGroup1 * MT1 * LDD + WorkGroup2 * strideD2) * bpe: the 64-bit address of the tile's first
    column. t: a temporary SGPR."""
    module.add(SMulI32(dst=sgpr(t), src0=wg1, src1=kernel["MacroTile1"], comment="first column"))
    module.add(SMulHIU32(dst=sgpr(sBase + 1), src0=sgpr(t), src1=sgpr("StridesD+0")))
    module.add(SMulI32(dst=sgpr(sBase), src0=sgpr(t), src1=sgpr("StridesD+0"), comment="first column * LDD"))
    module.add(SMulHIU32(dst=sgpr(t), src0=wg2, src1=sgpr("StridesD+1")))
    module.add(SAddU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=sgpr(t)))
    module.add(SMulI32(dst=sgpr(t), src0=wg2, src1=sgpr("StridesD+1")))
    module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr(t)))
    module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=0, comment="+ batch * strideD2"))
    module.add(SLShiftLeftB64(dst=sgpr(sBase, 2), shiftHex=int(log2(bpe(kernel))), src=sgpr(sBase, 2),
                              comment="bytes"))
    module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr("AddressD+0")))
    module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=sgpr("AddressD+1"), comment="+ D"))


def srdReady(writer):
    """The shadow init, ahead of the decide, leaves the address of the tile's first column in SrdD: D + WorkGroup2 *
    strideD2 * bpe + WorkGroup1 * MT1 * LDD * bpe (computeStoreSrdStart). Without it SrdD is set behind the loop."""
    return bool(writer.states.doShadowInit)


def _skipWaveWithoutColumn(module, kernel, t, done):
    """Branch to done in a wave none of whose lanes has a column to touch. t, t + 1: temporary SGPRs."""
    odd = oddWaveColumns(kernel)
    _columns(module, kernel, sgpr("WorkGroup1"), t)
    module.add(VReadfirstlaneB32(dst=sgpr(t + 1), src=vgpr("Serial"), comment="column of lane 0"))
    if odd is not None:
        module.add(SLShiftRightB32(dst=sgpr(t + 1), shiftHex=int(log2(kernel["WavefrontSize"])), src=sgpr(t + 1),
                                   comment="wave"))
        module.add(SBitcmp1B32(src0=sgpr(t + 1), src1=0, comment="an even wave touches nothing"))
        module.add(SCBranchSCC0(labelName=done.getLabelName()))
        module.add(SLShiftRightB32(dst=sgpr(t + 1), shiftHex=1, src=sgpr(t + 1)))
        module.add(SMulI32(dst=sgpr(t + 1), src0=sgpr(t + 1), src1=odd, comment="first column of the wave"))
    module.add(SCmpLeI32(src0=sgpr(t), src1=sgpr(t + 1), comment="no column in the wave: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))


def _lanes(module, k, vColumn="Serial"):
    """k: a number of columns in, out the lanes (of those on) whose column vColumn is less, signed."""
    module.add(VCmpLtI32(dst=sgpr(k), src0=vgpr(vColumn), src1=sgpr(k), comment="lanes with a column"))


def _oddWaveColumn(module, kernel, vColumn, vTmp, k, c):
    """oddWaveColumns c, in wave 2j + 1: vColumn = j * c + lane, with EXEC = the lanes below c. k: a temporary SGPR."""
    ws = kernel["WavefrontSize"]
    module.add(VAndB32(dst=vgpr(vColumn), src0=ws - 1, src1=vgpr("Serial"), comment="lane"))
    if c < ws:
        module.add(SMovB32(dst=sgpr(k), src=c, comment="columns per wave"))
        _lanes(module, k, vColumn)
        module.add(SMovB32(dst=EXEC(), src=sgpr(k)))
    if kernel["NumThreads"] > 2 * ws:
        module.add(VLShiftRightB32(dst=vgpr(vTmp), shiftHex=int(log2(2 * ws)), src=vgpr("Serial"),
                                   comment="j, wave 2j + 1"))
        module.add(VMadU32U24(dst=vgpr(vColumn), src0=vgpr(vTmp), src1=c, src2=vgpr(vColumn), comment="column"))


def _offsets(module, kernel, vOff, vZero, t, vColumn="Serial"):
    """vOff = vColumn * LDD bytes, vZero = 0. t: a temporary SGPR."""
    _lddBytes(module, kernel, t)
    module.add(VMulLOU32(dst=vgpr(vOff), src0=vgpr(vColumn), src1=sgpr(t), comment="column * LDD bytes"))
    module.add(VMovB32(dst=vgpr(vZero), src=0, comment="add 0"))


def _atomics(module, kernel, wg1, sBase, vOff, vZero, k, t):
    """One atomic per pass of NumThreads columns, each of the lanes that have a column, then all lanes on again. k: the
    lanes of the first pass. t: a temporary SGPR."""
    for p in range(numPasses(kernel)):
        if p:
            module.add(SMovB32(dst=EXEC(), src=-1, comment="all lanes"))
            module.add(SMulI32(dst=sgpr(t), src0=sgpr("StridesD+0"), src1=kernel["NumThreads"] * bpe(kernel)))
            module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr(t)))
            module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=0, comment="next pass"))
            _columns(module, kernel, wg1, k)
            module.add(SSubI32(dst=sgpr(k), src0=sgpr(k), src1=p * kernel["NumThreads"], comment="from pass %u on" % p))
            _lanes(module, k)
        module.add(SMovB32(dst=EXEC(), src=sgpr(k), comment="lanes that touch, pass %u" % p))
        module.add(GlobalAtomicAddU32SaddrNoRet(vgpr(vOff), vgpr(vZero), sgpr(sBase, 2),
                                                GLOBALModifiers(scope=CacheScope.SCOPE_SE),
                                                comment="+0: GL2 owns the line before the stores"))
    module.add(SMovB32(dst=EXEC(), src=-1, comment="all lanes"))


@contextmanager
def _touchVgprs(writer, kernel):
    """Two VGPRs that hold nothing at a touch. _UseSgprForGRO reserves one each for the buffer offsets of A and B up to
    the end of the unroll loop, which TDM never uses. Without them two of the pool: no register of the loop is free, so
    the pool may grow by them."""
    if kernel["_UseSgprForGRO"]:
        yield writer.startVgprGlobalReadOffsetA, writer.startVgprGlobalReadOffsetB
        return
    pair = [writer.vgprPool.checkOut(1, "PrefetchGL2Write " + what) for what in ("offset", "zero")]
    yield pair
    for v in pair[::-1]:
        writer.vgprPool.checkIn(v)


def _touch(module, writer, kernel, state):
    """The touch of a wave that touches: the lanes, their offsets, the address, then the atomics. state.sgpr ends here:
    it is one of the temporaries."""
    k, wg1, srd, odd = state.sgpr, sgpr("WorkGroup1"), srdReady(writer), oddWaveColumns(kernel)
    with writer.allocTmpSgpr(3, alignment=2, tag="PrefetchGL2Write touch") as tmp, \
            _touchVgprs(writer, kernel) as (vOff, vZero):
        base, t, vColumn = tmp.idx, tmp.idx + 2, "Serial"
        if odd is not None:
            vColumn = vOff
            _oddWaveColumn(module, kernel, vColumn, vZero, k, odd)
        _columns(module, kernel, wg1, k)
        _lanes(module, k, vColumn)
        _offsets(module, kernel, vOff, vZero, t, vColumn)
        if not srd:
            _address(module, kernel, wg1, sgpr("WorkGroup2"), base, t)
        if lastRowOnly(kernel):
            module.add(SLShiftLeftB32(dst=sgpr(t), shiftHex=int(log2(bpe(kernel))), src=sgpr("SizesFree+0"),
                                      comment="E = M * bpe: only the last tile along M touches"))
        else:
            _tileEnd(module, kernel, sgpr("WorkGroup0"), t)
        _lineStart(module, t)
        module.add(SAddU32(dst=sgpr(base), src0=sgpr("SrdD+0" if srd else base), src1=sgpr(t)))
        module.add(SAddCU32(dst=sgpr(base + 1), src0=sgpr("SrdD+1" if srd else base + 1), src1=0,
                            comment="the tile's first column + T"))
        _atomics(module, kernel, wg1, base, vOff, vZero, k, t)


class LoopState:
    """The SGPR that carries the decision from the prologue to the hooks, and the touch blocks to place."""

    def __init__(self, writer, kernel):
        # SuppressNoLoadLoop 0: 1 in a wave that touches, else 0. SuppressNoLoadLoop 1: the trigger, the decremented
        # counter of the loop copy that issues the last load, -1 without a touch.
        self.sgpr = writer.sgprPool.checkOut(1, tag="PrefetchGL2Write", preventOverflow=False)
        self.noTouch = -1 if kernel["SuppressNoLoadLoop"] else 0
        # SuppressNoLoadLoop=1: the touch blocks of the hooks, ahead of the loop (blocks).
        self.blockSpace = Module("PrefetchGL2Write touch blocks")
        # pgr1LoopDecide: the label behind the no-load loop's touch, which openLoop's test for one K-tile jumps to.
        self.pastTouch = Label(writer.labels.getNameInc("PGLW_Touched"), "") if pgr1LoopDecide(writer, kernel) else None

    def clear(self, module):
        module.add(SMovB32(dst=sgpr(self.sgpr), src=self.noTouch, comment="PrefetchGL2Write: no touch"))

    def release(self, writer):
        writer.sgprPool.checkIn(self.sgpr)


def _hookWithoutDecide(kernel):
    """PrefetchGlobalRead 2: the prologue's path of one K-tile, which decides only to touch in line (oneTileTouch), can
    reach a hook."""
    return kernel["PrefetchGlobalRead"] == 2 and (kernel["SuppressNoLoadLoop"] or not oneTileTest(kernel))


def init(kernel, state):
    """PrefetchGlobalRead 2, ahead of the prologue's branch for one K-tile."""
    module = Module("PrefetchGL2Write init")
    if _hookWithoutDecide(kernel):
        state.clear(module)
    return module


def decide(writer, kernel, state, where):
    """Right behind the prologue's last tensor load, where the wait for the first K-tile hides it (where: DECIDE_*):
    state.sgpr. DECIDE_ONE_TILE touches as well, in line."""
    module = Module("PrefetchGL2Write decide")
    module.addComment1("PrefetchGL2Write: the D lines this work-group starts and does not fill (%s)" % where)
    done = Label(writer.labels.getNameInc("PGLW_Decided"), "")
    if where != DECIDE_ONE_TILE and not _hookWithoutDecide(kernel):
        state.clear(module)
    with writer.allocTmpSgpr(2, tag="PrefetchGL2Write decide") as tmp:
        t = tmp.idx
        # First the tests that most tiles fail: a work-group that does not touch leaves after a few instructions.
        if isPersistent(kernel):
            # Nobody waits for the stores of the tiles before the last one. The cursor is at the next tile already.
            work = Component.TileProcessingStrategy.find(writer).staticPartition()
            module.add(SCmpLtU32(src0=sgpr(work.cursor), src1=sgpr(work.bound), comment="more tiles follow: skip"))
            module.add(SCBranchSCC1(labelName=done.getLabelName()))
        if lastRowOnly(kernel):
            _skipFullLastLine(module, kernel, t, done)
        _skipWithoutLine(module, kernel, sgpr("WorkGroup0"), t, done)
        if kernel["ClusterDim"] == [1, 1] and not isPersistent(kernel):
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
        _skipLongOffsets(module, kernel, t, done)
        if srdReady(writer):
            low = sgpr("SrdD+0")
        else:
            low = sgpr(t + 1)
            module.add(SMulI32(dst=low, src0=sgpr("WorkGroup2"), src1=sgpr("StridesD+1"), comment="batch * strideD2"))
            module.add(SLShiftLeftB32(dst=low, shiftHex=int(log2(bpe(kernel))), src=low))
            module.add(SAddU32(dst=low, src0=low, src1=sgpr("AddressD+0"), comment="D of the batch"))
        _skipUnaligned(module, kernel, low, t, done)
        _skipWaveWithoutColumn(module, kernel, t, done)
    if where == DECIDE_ONE_TILE:
        # Its only K-tile is loaded: the touch, in line.
        _touch(module, writer, kernel, state)
    elif kernel["SuppressNoLoadLoop"]:
        k = sgpr(state.sgpr)
        module.add(SSubU32(dst=k, src0=writer.loopCounter(kernel, writer.states.unrollIdx), src1=1))
        module.add(SMinU32(dst=k, src0=k, src1=kernel["PrefetchGlobalRead"],
                           comment="trigger: the decremented counter after the last load (n = 1: 0, never met)"))
    else:
        module.add(SMovB32(dst=sgpr(state.sgpr), src=1, comment="touch"))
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
    module.add(SCmpEQU32(src0=writer.loopCounter(kernel, writer.states.unrollIdx), src1=sgpr(state.sgpr),
                         comment="trigger?"))
    module.add(SCBranchSCC1(labelName=go.getLabelName(), comment="PrefetchGL2Write: after the last load"))
    module.add(ret)
    block = Module("PrefetchGL2Write touch")
    block.addComment1("PrefetchGL2Write: touch (after the last load)")
    block.add(go)
    _touch(block, writer, kernel, state)
    state.clear(block)
    block.add(SBranch(labelName=ret.getLabelName(), comment="back"))
    state.blockSpace.add(block)
    return module


def loopEndHook(writer, kernel, state):
    """SuppressNoLoadLoop=0: right after label_LoopEndL, in line, so that a wave that touches takes no branch."""
    module = Module("PrefetchGL2Write touch in line")
    skip = state.pastTouch or Label(writer.labels.getNameInc("PGLW_Touched"), "")
    module.addComment1("PrefetchGL2Write: touch (end of the loads)")
    module.add(SCmpEQU32(src0=sgpr(state.sgpr), src1=0, comment="the wave does not touch"))
    module.add(SCBranchSCC1(labelName=skip.getLabelName()))
    _touch(module, writer, kernel, state)
    module.add(skip)
    return module


def entryReady(writer, kernel, cVgprBase):
    """Whether the block at entry can be emitted: preloaded operands, the C VGPRs from cVgprBase and the SGPRs."""
    c = writer.states.c
    return not isPersistent(kernel) and GL2EntryPrefetch.idsFinalAtEntry(kernel) \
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
        base, t, k = tmp.idx, tmp.idx + 2, tmp.idx + 4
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
        # The VALU first: the SALU behind it hides its latency.
        _columns(module, kernel, wg1, k)
        _lanes(module, k)
        _offsets(module, kernel, vOff, vZero, t)
        _skipLongOffsets(module, kernel, t, ret)
        _skipWithoutLine(module, kernel, wg0, t, ret)
        _address(module, kernel, wg1, sgpr("WorkGroup2"), base, t)
        module.add(SAddU32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(t + 1)))
        module.add(SAddCU32(dst=sgpr(base + 1), src0=sgpr(base + 1), src1=0, comment="+ T"))
        _skipUnaligned(module, kernel, sgpr(base), t, ret)
        _atomics(module, kernel, wg1, base, vOff, vZero, k, t)
    module.add(SBranch(labelName=ret.getLabelName(), comment="back"))
    return {"go": go, "ret": ret, "module": module}
