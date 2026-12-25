# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PrefetchGL2Write: before a work-group stores D, touch the 256 B lines of D that it starts and leaves open.

  -1  auto (AUTO, the default), an input only: resolve() turns it into 1 where it pays (autoRule): a kernel of a
      measured problem type (AUTO_KINDS) that supports the touches (rejectReason), on a target whose GL2s the hardware
      keeps coherent (not gfx1250-strict); else into 0, no reject. Solution.assignPrefetchGL2Write resolves it once the
      derivation is final.
   0  off.
   1  on, rejected where unsupported (rejectReason), which includes kernels without clusters, persistent kernels and a
      compile-time GSU > 1: the touches have no benefit there now (a later optimization may take them). Auto mode
      generates the same code: it only decides where 1 goes.
A gfx1250 kernel name carries PGLW1 when the touches are in (Naming.py), so a kernel that runs out of registers with
them is not generated without them: it fails, and the report says so (KernelWriterAssembly.pglwShortOfRegisters). A
kernel without the touches keeps its name.

A store that fills part of a 256 B line waits until GL2 owns the line. A non-returning global_atomic_add_u32
of 0 to such a line, issued well before the stores, lets GL2 fetch it in the meantime. The atomic leaves
memory unchanged, so beta != 0 and C == D need no guard.

Which lines: in each column of its tile the work-group stores rows [r0, r0 + rows) of D, bytes [A, E). It
touches the 4 bytes at T = E & ~255 when T >= A and (E & 255) >= 4: the line that starts in its column
segment and that it does not fill. Those 4 bytes are its own, so a touch reads no other work-group's element,
no LDD padding and nothing outside D, and every line has at most one toucher. With D and LDD * bpe 256 B
aligned (else the work-group skips) the test is the same for every column: the work-group decides it once,
and lane c of pass p touches column p * NumThreads + c of the tile; after the prologue, when the odd waves have lanes
for all of them, lane l of wave 2j + 1 touches column j * c + l instead (oddWaveColumns). With MacroTile0 * bpe a
multiple of 256 (lastRowOnly) a full tile's segments are whole lines, so only the last tile along M can touch, and none
does when (M * bpe) & 255 < 4: every work-group of such a launch skips ahead of the other tests (_skipFullLastLine).

When: after the work-group's last A/B tensor load, decided at runtime from the K-tiles n:

  ENTRY  n <= 1 on kernels whose work-group ids are final at entry (GL2EntryPrefetch.idsFinalAtEntry): right
         after the cluster_id s_getreg (and the PrefetchGL2Entry block) an in-line test lets only the waves that
         can touch branch to a block behind the cluster remap's branch for a launch without a cluster
         (entryBranch). Ids from ttmp6/7/9, the idle C VGPRs.
  NLL    every other n. The decision (address, lane masks, the lanes' column offsets) is made right behind the
         prologue's last tensor load, so that the wait for the first K-tile hides it (decide): on the path of
         PrefetchGlobalRead 2 that loads the second K-tile (n >= 2), or behind the K-tile of PrefetchGlobalRead
         1 (with an ENTRY block and no tail loop on the path that enters the unroll loop: n = 1 is touched at ENTRY and
         jumps past the no-load loop's touch, pgr1LoopDecide). A touch is then the EXEC mask and the atomics.
         SuppressNoLoadLoop=0: in line after label_LoopEndL (n >= 2, or n >= 1 with PrefetchGlobalRead 1; a
         wave that does not touch branches over it). For n = 1 with PrefetchGlobalRead 2 the prologue's path of
         one K-tile decides and touches in line behind its only tensor load, unless an ENTRY block covers every
         n = 1 (no tail loop: n = 1 means K <= DepthU).
         SuppressNoLoadLoop=1: at the end of the unroll loop copy whose decremented LoopCounter equals the
         trigger: PrefetchGlobalRead for n > PGR (the next iteration loads nothing), else n - 1 (the end of the
         first iteration); none for n = 1. The touch sits in a block ahead of the loop, which only the waves
         that touch branch to.
         In a cluster barrier's wave-split loop (KernelWriter.clusterBarrierSplitWaveLoop) StinkyTofu runs the
         waves other than 0 in a copy of the loop, whose hooks would return into the loop of wave 0: there wave 0
         alone touches, every column of the tile in passes of its lanes, the other waves keep trigger -1. Correct
         with or without the split (the hooks of both loops are the same code).

Not generated (rejectReason) when the work-groups that share a line need not be in one cluster, so that the
line would be filled in another GL2: ClusterDim[0] * MacroTile0 * bpe(D) % 256 != 0. Skipped at runtime for
ArgType != 0, GSU > 1 (the work-group stores partial sums), D or LDD * bpe not 256 B aligned, M * bpe of 2^31 or
more and LDD * bpe * NumThreads of 2^31 or more, and at ENTRY for a launch without clusters of the compile-time
ClusterDim (the ids at entry assume it).
"""

from math import ceil, log2

from rocisa.code import Label, Module
from rocisa.container import EXEC, GLOBALModifiers, sgpr, vgpr
from rocisa.enum import CacheScope
from rocisa.instruction import GlobalAtomicAddU32SaddrNoRet, SAddCU32, SAddU32, SAndB32, SBfeU32, SBranch, \
    SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SCmpGeI32, SCmpGeU32, SCmpGtU32, SCmpLeI32, SCmpLeU32, SCmpLgU32, \
    SCmpLtI32, SCSelectB32, SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SMaxI32, SMinI32, SMinU32, SMovB32, \
    SMulHIU32, SMulI32, SOrB32, SSubI32, SSubU32, VAddU32, VAndB32, VMovB32, VMulLOU32, VReadfirstlaneB32

from ..Common import clusterEnabled
from ..ExecutionPolicy import isPersistent
from . import GL2EntryPrefetch

# PrefetchGL2Write=-1, an input only: resolve() turns it into 1 or 0 per kernel (autoRule).
AUTO = -1
# The problem types auto mode takes (GL2EntryPrefetch.autoKind): the measured ones on gfx1250; others are added
# here once measured.
AUTO_KINDS = ("bf16",)
# HalfPLR values auto mode leaves out. 3 (measured with BF16 TN kernels on gfx1250):
#   - the touches gained nothing: mean of four problems, 9 rounds: -0.16 +- 0.04 % alone, +0.06 % with PrefetchGL2Entry;
#   - they raise the VGPR peak closer to the limit than in any other kernel measured, to 1015 of 1024, and a kernel that
#     runs out of registers with the touches is not generated.
AUTO_OFF_HALF_PLR = (3,)
LINE = 256
# Bytes of the touched dword, which must be the work-group's own.
TOUCH_BYTES = 4
# SGPRs of the ENTRY block: the 64-bit address, 4 temporaries, the columns and a lane mask.
NUM_ENTRY_SGPRS = 8
# SGPRs of the ENTRY test (entryBranch).
NUM_ENTRY_TEST_SGPRS = 3
# VGPRs of a touch: the column offsets and the zero.
NUM_VGPRS = 2
# Where the decide goes (decide): the prologue's path that loads the second K-tile of PrefetchGlobalRead 2 (n >= 2),
# its path of one K-tile (n = 1: decides and touches), behind the K-tile of PrefetchGlobalRead 1 (any n).
DECIDE_PGR2, DECIDE_ONE_TILE, DECIDE_PGR1 = "PGR2", "one K-tile", "PGR1"
# PrefetchGlobalRead 1 when one K-tile is covered by ENTRY (pgr1LoopDecide): on the path that enters the unroll loop (n >= 2).
DECIDE_PGR1_LOOP = "PGR1, n >= 2"


def bpe(kernel):
  return int(kernel["ProblemType"]["DestDataType"].numBytes())


def numPasses(kernel):
  """Passes of NumThreads columns that cover the MacroTile1 columns of a tile (one SGPR lane mask each)."""
  return ceil(kernel["MacroTile1"] / kernel["NumThreads"])


def wave0Touch(kernel):
  """SuppressNoLoadLoop=1 in a cluster barrier's wave-split loop: wave 0 alone touches, in the loop it runs."""
  from ..KernelWriter import clusterBarrierSplitWaveLoop
  return bool(kernel["SuppressNoLoadLoop"]) and clusterBarrierSplitWaveLoop(kernel)


def wave0Passes(kernel):
  """Passes of wave-size columns that cover the MacroTile1 columns of a tile."""
  return ceil(kernel["MacroTile1"] / kernel["WavefrontSize"])


def oddWaveColumns(kernel):
  """Columns per odd wave when the odd waves cover the tile's columns in one pass: lane l of wave 2j + 1 touches column
  j * c + l, so that the even waves (wave 0 signals the cluster barrier, and the even waves load A in many TDM kernels)
  take no touch. None: lane c of pass p of every wave touches column p * NumThreads + c (one wave, the wave-split loop of
  wave 0, or more columns than the odd waves have lanes)."""
  ws = kernel["WavefrontSize"]
  nw = kernel["NumThreads"] // ws
  if nw < 2 or wave0Touch(kernel):
    return None
  c = ceil(kernel["MacroTile1"] / (nw // 2))
  return c if c <= ws else None


def rejectReason(state, isa):
  """Why PrefetchGL2Write=1 cannot be generated, or None."""
  pt = state["ProblemType"]
  if tuple(isa) != (12, 5, 0):
    return "PrefetchGL2Write requires gfx1250"
  # The touches have no benefit now in these kernels; a later optimization may take them.
  if not clusterEnabled(state["ClusterDim"]):
    return "PrefetchGL2Write requires clusters of more than one work-group"
  if isPersistent(state):
    return "PrefetchGL2Write does not support persistent kernels"
  if state["GlobalSplitU"] > 1:
    return "PrefetchGL2Write does not support a compile-time GlobalSplitU > 1: D holds partial sums"
  if state["WavefrontSize"] != 32:
    return "PrefetchGL2Write requires wave32: a lane mask is one SGPR"
  if not (state["enableTDMA"] and state["enableTDMB"]):
    return "PrefetchGL2Write requires tensor loads of A and B"
  if list(pt["IndexAssignmentsA"]) != [3, 0, 2] or list(pt["IndexAssignmentsB"]) != [3, 1, 2]:
    return "PrefetchGL2Write supports K-contiguous A and B with one batch index (Alik_Bljk) only"
  if pt["UseInitialStridesCD"]:
    return "PrefetchGL2Write requires contiguous columns of D"
  if pt["DestDataType"].numBytes() not in (1, 2, 4, 8):
    return "PrefetchGL2Write requires D elements of 1, 2, 4 or 8 bytes"
  if pt["Batched"] and not pt["StridedBatched"]:
    return "PrefetchGL2Write does not support StridedBatched=False: D is a pointer array"
  if pt["GroupedGemm"]:
    return "PrefetchGL2Write does not support GroupedGemm"
  if not pt["SupportUserArgs"]:
    return "PrefetchGL2Write requires SupportUserArgs: its ArgType guard reads the ArgType sgpr"
  if pt["Sparse"]:
    return "PrefetchGL2Write does not support Sparse"
  if pt.get("FusedA2A", "Disabled") != "Disabled":
    return "PrefetchGL2Write does not support FusedA2A"
  if state["UseSubtileImpl"] or state.get("UseLoopModel", False):
    return "PrefetchGL2Write requires the default unroll loop (no subtile or loop model)"
  if not state["PrefetchGlobalRead"] or state["PrefetchGlobalRead"] > 2:
    return "PrefetchGL2Write requires PrefetchGlobalRead 1 or 2"
  if state["UnrollLoopSwapGlobalReadOrder"] or state["DirectToVgprA"] or state["DirectToVgprB"] \
      or state["AdaptiveGemmNTAB"]:
    return "PrefetchGL2Write requires one unroll loop (no UnrollLoopSwapGlobalReadOrder, DirectToVgpr or " \
           "AdaptiveGemmNTAB)"
  if (state["ClusterDim"][0] * state["MacroTile0"] * pt["DestDataType"].numBytes()) % LINE:
    return "PrefetchGL2Write requires that the work-groups sharing a D line are in one cluster: " \
           "ClusterDim[0] * MacroTile0 * bpe(D) must be a multiple of 256"
  # A line that the touch made GL2 own and that a non-temporal store then writes is slow: with th:TH_STORE_NT on the
  # D stores (TemporalHintD 1) the touches made BF16 TN kernels on gfx1250 16-31 % slower, with clusters as well (the
  # same kernels without the hint: 5-7 % faster). TemporalHintD and NonTemporalD set the D store's cache modifiers
  # together; their other values were not measured, so any value other than 0 is not supported.
  if state.get("TemporalHintD", 0) or state.get("NonTemporalD", 0):
    return "PrefetchGL2Write requires D stores without cache hints (TemporalHintD 0, NonTemporalD 0): a " \
           "non-temporal store to a touched line is slow"
  return None


def autoRule(state, isa, mtypeNC):
  """PrefetchGL2Write=-1 generates the touches: a measured problem type (AUTO_KINDS; TN, not fused all-to-all or
  subtile: GL2EntryPrefetch.autoKind) that supports them (rejectReason), of a HalfPLR not in AUTO_OFF_HALF_PLR.
  mtypeNC: the target may map memory non-coherent (the MTypeNC capability: gfx1250-strict, which shares gfx1250's ISA);
  the touches rely on a line having one owner among the GL2s and were not measured there, so auto is off."""
  return not mtypeNC and GL2EntryPrefetch.autoKind(state) in AUTO_KINDS \
      and int(state.get("HalfPLR", 0)) not in AUTO_OFF_HALF_PLR and rejectReason(state, isa) is None


def resolvable(state):
  """The state holds the derived parameters autoRule reads (a logic file's solution, which the library build derives
  again), so a name can be resolved from it as it is (Naming)."""
  return all(k in state for k in ("enableTDMA", "enableTDMB", "MacroTile0"))


def resolve(state, isa, mtypeNC):
  """Resolves the input PrefetchGL2Write of a solution whose derivation is final: -1 (AUTO) becomes 1 where autoRule
  takes the kernel, else 0. Returns why the solution cannot be generated (1 where unsupported: rejectReason; a value
  other than -1, 0 and 1), or None. mtypeNC: see autoRule."""
  value = state["PrefetchGL2Write"]
  if value == AUTO:
    state["PrefetchGL2Write"] = 1 if autoRule(state, isa, mtypeNC) else 0
  elif value == 1:
    return rejectReason(state, isa)
  elif value != 0:
    return "PrefetchGL2Write takes -1 (auto), 0 (off) or 1 (on), not %s" % (value,)
  return None


def lastRowOnly(kernel):
  """With D and LDD * bpe 256 B aligned and MacroTile0 * bpe a multiple of 256, a full tile's column segments are whole
  lines: only a tile of fewer than MacroTile0 rows, the last along M, leaves a line open."""
  return kernel["MacroTile0"] * bpe(kernel) % LINE == 0


def pgr1LoopDecide(writer, kernel):
  """SuppressNoLoadLoop=0, PrefetchGlobalRead 1, an ENTRY block and no tail loop: one K-tile means K <= DepthU, which ENTRY
  touches, so the decide goes on the path that enters the unroll loop (behind openLoop's test for one K-tile, still ahead
  of the wait for the first K-tile) and that test jumps past the no-load loop's touch: one K-tile runs no W code there."""
  return not kernel["SuppressNoLoadLoop"] and kernel["PrefetchGlobalRead"] == 1 and writer.states.pglwEntry \
      and kernel["NoTailLoop"]


def oneTileTouch(writer, kernel):
  """SuppressNoLoadLoop=0, PrefetchGlobalRead 2: the prologue's path of one K-tile decides and touches, as n = 1 can
  happen, unless the ENTRY block touches for every n = 1 (no tail loop: n = 1 means K <= DepthU)."""
  return not kernel["SuppressNoLoadLoop"] and kernel["PrefetchGlobalRead"] == 2 \
      and kernel["AssertSummationElementMultiple"] % (kernel["DepthU"] * 2) != 0 \
      and not (writer.states.pglwEntry and kernel["NoTailLoop"])


def _skipFullLastLine(module, kernel, sTmp, done):
  """Ahead of the other tests in a lastRowOnly kernel: branch to done when (M * bpe) & 255 < 4, as then no work-group of
  the launch touches (the last tile along M starts at a multiple of 256 B and ends at M * bpe)."""
  # The mask keeps the bits of M that make (M * bpe) & 255 at least TOUCH_BYTES; s_and leaves SCC = (result != 0).
  module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("SizesFree+0"), src1=(LINE - TOUCH_BYTES) // bpe(kernel),
                     comment="PrefetchGL2Write: (M * bpe) & 255 >= 4"))
  module.add(SCBranchSCC0(labelName=done.getLabelName(),
                          comment="the last D line is full or holds fewer than 4 bytes: no touch in the launch"))


def _skipUnlessPlainStore(module, writer, kernel, sTmp, done, argTypeRawSgpr=None):
  """Branch to done unless the work-group stores its tile of the GEMM's D: ArgType 0 and GSU 1."""
  GL2EntryPrefetch.skipUnlessArgsHoldAB(module, kernel, done, sTmp, argTypeRawSgpr=argTypeRawSgpr)
  if GL2EntryPrefetch.hasRuntimeGSU(kernel):
    module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="GSU"))
    module.add(SCmpGtU32(src0=sgpr(sTmp), src1=1, comment="GSU > 1 (partial sums): skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))


def _plan(module, kernel, ids, sBase, sCols, t, done, lddReady=None):
  """sBase = the 64-bit address of the line to touch in the tile's first column, t + 1 = LDD bytes, sCols = the
  tile's columns (> 0). Branches to done when the work-group touches nothing. ids: WorkGroup0/1/2 operands
  (WorkGroup2 None when not batched), not in t..t+3. t: 4 temporary SGPRs, t even. lddReady(module): code to add as
  soon as t + 1 holds the LDD bytes (a VALU whose latency the rest hides)."""
  wg0, wg1, wg2 = ids
  shift = int(log2(bpe(kernel)))
  mt0, mt1, nt = kernel["MacroTile0"], kernel["MacroTile1"], kernel["NumThreads"]
  # A shift leaves SCC = (result != 0).
  module.add(SLShiftRightB32(dst=sgpr(t), shiftHex=31 - shift, src=sgpr("SizesFree+0"),
                             comment="M * bpe >= 2^31: skip"))
  module.add(SCBranchSCC1(labelName=done.getLabelName()))
  # The SADDR form adds the VGPR offset as a signed 32-bit value: a pass of NumThreads columns stays below 2^31.
  if nt & (nt - 1) == 0:
    module.add(SLShiftRightB32(dst=sgpr(t), shiftHex=31 - shift - int(log2(nt)), src=sgpr("StridesD+0"),
                               comment="%u columns of LDD >= 2^31 bytes: skip" % nt))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
  elif shift:
    module.add(SLShiftRightB32(dst=sgpr(t), shiftHex=32 - shift, src=sgpr("StridesD+0"),
                               comment="LDD * bpe >= 2^32: skip"))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
  if shift:
    module.add(SLShiftLeftB32(dst=sgpr(t + 1), shiftHex=shift, src=sgpr("StridesD+0"), comment="LDD bytes"))
  else:
    module.add(SMovB32(dst=sgpr(t + 1), src=sgpr("StridesD+0"), comment="LDD bytes"))
  if lddReady is not None:
    lddReady(module)
  if nt & (nt - 1):
    module.add(SMulHIU32(dst=sgpr(t), src0=sgpr(t + 1), src1=2 * nt,
                         comment="%u columns of LDD >= 2^31 bytes: skip" % nt))
    module.add(SCmpLgU32(src0=sgpr(t), src1=0))
    module.add(SCBranchSCC1(labelName=done.getLabelName()))
  # The tile's column segment: rows [r0, r0 + rows), R = rows * bpe bytes, ending E = r0 * bpe + R bytes into
  # the 256 B aligned column. Signed: a work-group past M has no rows.
  module.add(SMulI32(dst=sgpr(t + 2), src0=wg0, src1=mt0, comment="r0 = WorkGroup0 * MT0"))
  module.add(SSubI32(dst=sgpr(t + 3), src0=sgpr("SizesFree+0"), src1=sgpr(t + 2), comment="rows left"))
  module.add(SMinI32(dst=sgpr(t + 3), src0=sgpr(t + 3), src1=mt0, comment="rows of the tile"))
  module.add(SCmpLtI32(src0=sgpr(t + 3), src1=ceil(TOUCH_BYTES / bpe(kernel)), comment="R < 4: skip"))
  module.add(SCBranchSCC1(labelName=done.getLabelName()))
  if shift:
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
  # Columns [WorkGroup1 * MT1, + cols). Signed: a work-group past N has none.
  module.add(SMulI32(dst=sgpr(t + 3), src0=wg1, src1=mt1, comment="first column"))
  module.add(SSubI32(dst=sgpr(sCols), src0=sgpr("SizesFree+1"), src1=sgpr(t + 3), comment="columns left"))
  module.add(SMinI32(dst=sgpr(sCols), src0=sgpr(sCols), src1=mt1, comment="columns of the tile"))
  module.add(SCmpLtI32(src0=sgpr(sCols), src1=1, comment="no column: skip"))
  module.add(SCBranchSCC1(labelName=done.getLabelName()))
  # 64-bit base = D + WorkGroup2 * strideD2 * bpe + WorkGroup1 * MT1 * LDD * bpe + T
  module.add(SMulHIU32(dst=sgpr(sBase + 1), src0=sgpr(t + 3), src1=sgpr(t + 1)))
  module.add(SMulI32(dst=sgpr(sBase), src0=sgpr(t + 3), src1=sgpr(t + 1), comment="first column * LDD bytes"))
  module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr(t + 2)))
  module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=0, comment="+ T"))
  if wg2 is not None:
    module.add(SMulHIU32(dst=sgpr(t + 3), src0=wg2, src1=sgpr("StridesD+1")))
    module.add(SMulI32(dst=sgpr(t + 2), src0=wg2, src1=sgpr("StridesD+1"), comment="batch * strideD2"))
    if shift:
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
  wave column, 0, wave size). pair: 2 temporary SGPRs, even. Wave32 only (an EXEC of 32 bits)."""
  module.add(SSubI32(dst=sgpr(sMask), src0=sgpr(sCols), src1=sgpr(sWaveCol), comment="columns from lane 0 of the wave"))
  if p:
    module.add(SSubI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=p * kernel["NumThreads"], comment="in pass %u" % p))
  module.add(SMaxI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=0))
  module.add(SMinI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=kernel["WavefrontSize"]))
  # 64-bit: n may be the wave size.
  module.add(SLShiftLeftB64(dst=sgpr(pair, 2), shiftHex=sgpr(sMask), src=1))
  module.add(SSubU32(dst=sgpr(sMask), src0=sgpr(pair), src1=1, comment="lanes that touch, pass %u" % p))


def _wave0Mask(module, kernel, sMask, sCols, pair, p):
  """sMask = the lanes of wave 0 with a column in pass p of wave-size columns: 2^n - 1, n = clamp(cols - p * wave
  size, 0, wave size). pair: 2 temporary SGPRs, even."""
  ws = kernel["WavefrontSize"]
  if p:
    module.add(SSubI32(dst=sgpr(sMask), src0=sgpr(sCols), src1=p * ws, comment="columns in pass %u" % p))
    module.add(SMinI32(dst=sgpr(sMask), src0=sgpr(sMask), src1=ws))
  else:
    module.add(SMinI32(dst=sgpr(sMask), src0=sgpr(sCols), src1=ws, comment="columns in pass 0"))
  # 64-bit: n may be the wave size.
  module.add(SLShiftLeftB64(dst=sgpr(pair, 2), shiftHex=sgpr(sMask), src=1))
  module.add(SSubU32(dst=sgpr(sMask), src0=sgpr(pair), src1=1, comment="lanes that touch, pass %u" % p))


def _offsets(module, kernel, vOff, vZero, sLdd):
  """vOff = Serial * LDD bytes, the lane's column; vZero = 0, written last."""
  module.add(VMulLOU32(dst=vgpr(vOff), src0=vgpr("Serial"), src1=sgpr(sLdd), comment="column * LDD bytes"))
  module.add(VMovB32(dst=vgpr(vZero), src=0, comment="add 0"))


def _oddWaveMask(module, kernel, sMask, sCols, sWaveCol, pair, c):
  """oddWaveColumns c: sWaveCol = the first column of the wave, j * c for wave 2j + 1; sMask = the lanes with a column,
  2^n - 1, n = clamp(cols - sWaveCol, 0, c), 0 for an even wave. pair: 2 temporary SGPRs, even."""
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


def _atomic(module, kernel, sBase, sMask, vOff, vZero, p):
  module.add(SMovB32(dst=EXEC(), src=sgpr(sMask), comment="lanes that touch, pass %u" % p))
  module.add(GlobalAtomicAddU32SaddrNoRet(vgpr(vOff), vgpr(vZero), sgpr(sBase, 2),
                                          GLOBALModifiers(scope=CacheScope.SCOPE_SE),
                                          comment="+0: GL2 owns the line before the stores"))


def _nextPass(module, sBase, sStep):
  module.add(SAddU32(dst=sgpr(sBase), src0=sgpr(sBase), src1=sgpr(sStep)))
  module.add(SAddCU32(dst=sgpr(sBase + 1), src0=sgpr(sBase + 1), src1=0, comment="next pass"))


def _touch(module, writer, kernel, state, sTmp):
  """The touch with the masks and the column offsets of the state: one global_atomic_add_u32 of 0 per pass, lane c of
  pass p at column p * NumThreads + c, then all lanes on again. Advances state.base."""
  if len(state.masks) > 1:
    shift = int(log2(bpe(kernel)))
    if shift:
      module.add(SLShiftLeftB32(dst=sgpr(sTmp), shiftHex=shift, src=sgpr("StridesD+0"), comment="LDD bytes"))
    else:
      module.add(SMovB32(dst=sgpr(sTmp), src=sgpr("StridesD+0"), comment="LDD bytes"))
    module.add(SMulI32(dst=sgpr(sTmp), src0=sgpr(sTmp), src1=kernel["NumThreads"], comment="bytes per pass"))
  for p, m in enumerate(state.masks):
    if p:
      _nextPass(module, state.base, sTmp)
    _atomic(module, kernel, state.base, m, state.vOff, state.vZero, p)
  module.add(SMovB32(dst=EXEC(), src=-1, comment="all lanes"))


def _touchWave0(module, writer, kernel, state, t):
  """The touch of wave 0 in a wave-split loop: lane c of pass p at column p * wave size + c (state.vOff: Serial is the
  lane of wave 0), the lane masks from state.cols; the passes past the last column are skipped. Advances state.base.
  t: 4 temporary SGPRs, t even."""
  ws, passes = kernel["WavefrontSize"], wave0Passes(kernel)
  vOff, vZero = state.vOff, state.vZero
  end = Label(writer.labels.getNameInc("PGLW_Wave0Done"), "")
  if passes > 1:
    shift = int(log2(bpe(kernel)))
    if shift:
      module.add(SLShiftLeftB32(dst=sgpr(t), shiftHex=shift, src=sgpr("StridesD+0"), comment="LDD bytes"))
    else:
      module.add(SMovB32(dst=sgpr(t), src=sgpr("StridesD+0"), comment="LDD bytes"))
    module.add(SMulI32(dst=sgpr(t), src0=sgpr(t), src1=ws, comment="bytes per pass"))
  for p in range(passes):
    if p:
      module.add(SCmpLeI32(src0=sgpr(state.cols), src1=p * ws, comment="no column past pass %u" % (p - 1)))
      module.add(SCBranchSCC1(labelName=end.getLabelName()))
      _nextPass(module, state.base, t)
    _wave0Mask(module, kernel, t + 1, state.cols, t + 2, p)
    _atomic(module, kernel, state.base, t + 1, vOff, vZero, p)
  if passes > 1:
    module.add(end)
  module.add(SMovB32(dst=EXEC(), src=-1, comment="all lanes"))


class LoopState:
  """The SGPRs and VGPRs that carry the decision from the prologue to the hooks, and the touch blocks to place."""

  def __init__(self, writer, kernel):
    self.base = writer.sgprPool.checkOutAligned(2, 2, tag="PrefetchGL2Write base", preventOverflow=False)
    # In a wave-split loop wave 0 alone touches, its lane masks from the tile's columns (wave0Touch).
    self.wave0 = wave0Touch(kernel)
    self.cols = writer.sgprPool.checkOut(1, tag="PrefetchGL2Write columns", preventOverflow=False) \
        if self.wave0 else None
    self.masks = [] if self.wave0 else \
        [writer.sgprPool.checkOut(1, tag="PrefetchGL2Write lanes", preventOverflow=False)
         for _ in range(numPasses(kernel))]
    self.trigger = writer.sgprPool.checkOut(1, tag="PrefetchGL2Write trigger", preventOverflow=False) \
        if kernel["SuppressNoLoadLoop"] else None
    # The lanes' column offsets (Serial * LDD bytes) and the zero, set by the decide, read by the touches.
    self.vOff = writer.vgprPool.checkOut(1, "PrefetchGL2Write offset")
    self.vZero = writer.vgprPool.checkOut(1, "PrefetchGL2Write zero")
    # SuppressNoLoadLoop=1: the touch blocks of the hooks, ahead of the loop (blocks).
    self.blockSpace = None
    # pgr1LoopDecide: the label behind the no-load loop's touch, which openLoop's test for one K-tile jumps to.
    self.pastTouch = Label(writer.labels.getNameInc("PGLW_Touched"), "") if pgr1LoopDecide(writer, kernel) else None

  def release(self, writer):
    writer.sgprPool.checkIn(self.base)
    if self.cols is not None:
      writer.sgprPool.checkIn(self.cols)
    for m in self.masks:
      writer.sgprPool.checkIn(m)
    if self.trigger is not None:
      writer.sgprPool.checkIn(self.trigger)
    writer.vgprPool.checkIn(self.vZero)
    writer.vgprPool.checkIn(self.vOff)


def registerCost(kernel):
  """The VGPRs and SGPRs LoopState holds from the prologue to the last hook, through the unroll loop."""
  return NUM_VGPRS, 2 + (1 if wave0Touch(kernel) else numPasses(kernel)) + bool(kernel["SuppressNoLoadLoop"])


def init(writer, kernel, state):
  """PrefetchGlobalRead 2, ahead of the prologue's branch for one K-tile: SuppressNoLoadLoop's trigger says no touch,
  for n = 1, whose path does not decide."""
  module = Module("PrefetchGL2Write init")
  if state.trigger is not None:
    module.add(SMovB32(dst=sgpr(state.trigger), src=-1, comment="PrefetchGL2Write: no touch"))
  return module


def decide(writer, kernel, state, where):
  """Right behind the prologue's last tensor load, where the wait for the first K-tile hides it (where: DECIDE_*):
  state.base, state.vOff / vZero, state.masks (masks[0] 0: no touch) or, in a wave-split loop, state.cols (wave 0
  only), and with SuppressNoLoadLoop state.trigger (-1: no touch; set by init for PrefetchGlobalRead 2).
  A lastRowOnly launch that touches nothing leaves right behind the values that tell the hooks so
  (_skipFullLastLine). DECIDE_ONE_TILE touches as well, in line."""
  module = Module("PrefetchGL2Write decide")
  module.addComment1("PrefetchGL2Write: the D lines this work-group starts and does not fill (%s)" % where)
  odd = None if state.wave0 else oddWaveColumns(kernel)
  done = Label(writer.labels.getNameInc("PGLW_Decided"), "")
  counter = writer.loopCounter(kernel, writer.states.unrollIdx)
  if state.masks:
    module.add(SMovB32(dst=sgpr(state.masks[0]), src=0, comment="no touch"))
  if state.trigger is not None and where == DECIDE_PGR1:
    module.add(SMovB32(dst=sgpr(state.trigger), src=-1, comment="no touch"))
  with writer.allocTmpSgpr(4, alignment=2, tag="PrefetchGL2Write decide") as tmp:
    t = tmp.idx
    if lastRowOnly(kernel):
      _skipFullLastLine(module, kernel, t, done)
    _skipUnlessPlainStore(module, writer, kernel, t, done)
    # The path of PrefetchGlobalRead 2's second K-tile and the one that enters the loop of pgr1LoopDecide have n >= 2.
    if where not in (DECIDE_PGR2, DECIDE_PGR1_LOOP):
      if kernel["SuppressNoLoadLoop"]:
        module.add(SCmpLeU32(src0=counter, src1=1, comment="at most one K-tile: no iteration ends before the last"))
        module.add(SCBranchSCC1(labelName=done.getLabelName()))
      elif writer.states.pglwEntry:
        # The test of entryBranch: with a tail loop one K-tile can also mean DepthU < K < 2 * DepthU.
        module.add(SCmpLeU32(src0=sgpr("SizesSum+0"), src1=kernel["DepthU"], comment="K <= DepthU: touched at entry"))
        module.add(SCBranchSCC1(labelName=done.getLabelName()))
    batched = kernel["ProblemType"]["NumIndicesC"] > 2
    ids = (sgpr("WorkGroup0"), sgpr("WorkGroup1"), sgpr("WorkGroup2") if batched else None)
    if state.wave0:
      # The waves other than 0 run a copy of the loop, whose hooks would return into the loop of wave 0.
      module.add(SCmpLgU32(src0=sgpr("WaveIdx"), src1=0, comment="wave-split loop: wave 0 alone touches"))
      module.add(SCBranchSCC1(labelName=done.getLabelName()))
      _plan(module, kernel, ids, state.base, state.cols, t, done)
    else:
      with writer.allocTmpSgpr(1, tag="PrefetchGL2Write columns") as cols:
        _plan(module, kernel, ids, state.base, cols.idx, t, done)
        if odd is None:
          _waveColumn(module, kernel, t)
          for p, m in enumerate(state.masks):
            _laneMask(module, kernel, m, cols.idx, t, t + 2, p)
        else:
          _oddWaveMask(module, kernel, state.masks[0], cols.idx, t, t + 2, odd)
    # The lanes' column offsets (t + 1: LDD bytes, from _plan; t: the wave's first column of the odd waves).
    if odd is None:
      _offsets(module, kernel, state.vOff, state.vZero, t + 1)
    else:
      _oddWaveOffsets(module, kernel, state.vOff, state.vZero, t + 1, t)
    if state.trigger is not None:
      if not state.wave0:
        module.add(SCmpEQU32(src0=sgpr(state.masks[0]), src1=0, comment="no lane of the wave touches"))
        module.add(SCBranchSCC1(labelName=done.getLabelName()))
      module.add(SSubU32(dst=sgpr(t), src0=counter, src1=1))
      module.add(SMinU32(dst=sgpr(state.trigger), src0=sgpr(t), src1=kernel["PrefetchGlobalRead"],
                         comment="trigger: the decremented counter after the last load, at least 1 iteration"))
    if where == DECIDE_ONE_TILE:
      # Its only K-tile is loaded: the touch, in line.
      module.add(SCmpEQU32(src0=sgpr(state.masks[0]), src1=0, comment="no lane of the wave touches"))
      module.add(SCBranchSCC1(labelName=done.getLabelName()))
      _touch(module, writer, kernel, state, t)
  module.add(done)
  return module


def blocks(writer, kernel, state):
  """SuppressNoLoadLoop=1, ahead of the loop and behind the prologue's waits: a branch over the place of the hooks'
  touch blocks. A block behind the loop's back edge would make the label it returns to look like the head of a loop
  to StinkyTofu (a later branch targets it); one ahead of the prologue's waits would merge the joins they sit at."""
  module = Module("PrefetchGL2Write touch blocks")
  over = Label(writer.labels.getNameInc("PGLW_BlocksEnd"), "")
  module.add(SBranch(labelName=over.getLabelName(), comment="PrefetchGL2Write: over the touch blocks"))
  state.blockSpace = Module("PrefetchGL2Write touch blocks")
  module.add(state.blockSpace)
  module.add(over)
  return module


def _block(writer, kernel, state, ret, comment):
  """A touch block: label, touch, branch back to ret. Returns (label, module)."""
  go = Label(writer.labels.getNameInc("PGLW_Touch"), "")
  block = Module("PrefetchGL2Write touch")
  block.addComment1("PrefetchGL2Write: touch (%s)" % comment)
  block.add(go)
  if state.wave0:
    with writer.allocTmpSgpr(4, alignment=2, tag="PrefetchGL2Write touch") as tmp:
      _touchWave0(block, writer, kernel, state, tmp.idx)
  else:
    with writer.allocTmpSgpr(1, tag="PrefetchGL2Write touch") as tmp:
      _touch(block, writer, kernel, state, tmp.idx)
  block.add(SBranch(labelName=ret.getLabelName(), comment="back"))
  return go, block


def loopCopyHook(writer, kernel, state):
  """SuppressNoLoadLoop=1: at the end of a copy of the unroll loop, after its exit test: compare the decremented
  counter with the trigger, branch to a touch block (state.blockSpace), the return label."""
  assert state.blockSpace is not None, "PrefetchGL2Write: a hook without a place for its block"
  counter = writer.loopCounter(kernel, writer.states.unrollIdx)
  module = Module("PrefetchGL2Write hook")
  ret = Label(writer.labels.getNameInc("PGLW_Touched"), "")
  go, block = _block(writer, kernel, state, ret, "after the last load")
  module.add(SCmpEQU32(src0=counter, src1=sgpr(state.trigger), comment="trigger?"))
  module.add(SCBranchSCC1(labelName=go.getLabelName(), comment="PrefetchGL2Write: after the last load"))
  module.add(ret)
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
    _touch(module, writer, kernel, state, tmp.idx)
  module.add(skip)
  return module


def entryReady(writer, kernel, preloaded, cVgprBase):
  """Whether the ENTRY block can be emitted: preloaded operands, the C VGPRs past cVgprBase and the SGPRs."""
  batched = kernel["ProblemType"]["NumIndicesC"] > 2
  return GL2EntryPrefetch.idsFinalAtEntry(kernel) and preloaded(("SizesFree", 2), ("SizesSum", 1), ("AddressD", 2),
                                            ("StridesD", 1 + batched)) \
      and writer.states.c.numVgprValu >= cVgprBase - writer.states.c.startVgprValu + NUM_VGPRS \
      and writer.tmpSgprFits(NUM_ENTRY_SGPRS, 2)


def entryWaves(kernel):
  """Waves with a column of the tile in some pass: the first ceil(min(MacroTile1, NumThreads) / wave size)."""
  return ceil(min(kernel["MacroTile1"], kernel["NumThreads"]) / kernel["WavefrontSize"])


def entryLineGroup(kernel):
  """With D and LDD * bpe 256 B aligned and MacroTile0 * bpe = s < 256 dividing 256, only the first of every 256 / s
  work-groups along M starts a line (its column segments start at a multiple of 256 B); else 1 (any may)."""
  s = kernel["MacroTile0"] * bpe(kernel)
  return LINE // s if s < LINE and LINE % s == 0 else 1


def entryBranch(writer, kernel, block, sTmp):
  """In line at ENTRY: only the waves that can touch branch to the block (entryBlock), which returns behind the
  branch; the others fall through, without a branch. Can touch: K <= DepthU, a wave with a column of the tile
  (WaveIdx < entryWaves), D and LDD * bpe 256 B aligned (the block skips them otherwise) and, for entryLineGroup k > 1,
  wg_x % k == 0 (the cluster's x is a multiple of k by the cluster rule, so wg_x % k == WorkGroup0 % k for a launch of
  the compile-time shape; the block skips any other launch), with lastRowOnly a tile of fewer than MacroTile0
  rows. The block keeps every test. A lastRowOnly launch that touches nothing branches over the test first
  (_skipFullLastLine). sTmp: NUM_ENTRY_TEST_SGPRS SGPRs, dead here; WaveIdx is set ahead of it."""
  module = Module("PrefetchGL2Write entry branch")
  s0, s1 = sgpr(sTmp), sgpr(sTmp + 1)
  if lastRowOnly(kernel):
    _skipFullLastLine(module, kernel, sTmp, block["ret"])
  module.add(SCmpGtU32(src0=sgpr("SizesSum+0"), src1=kernel["DepthU"], comment="PrefetchGL2Write: K > DepthU"))
  module.add(SCSelectB32(dst=s0, src0=1, src1=0))
  waves, ws = entryWaves(kernel), kernel["WavefrontSize"]
  if waves < kernel["NumThreads"] // ws:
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
    module.add(SAndB32(dst=s1, src0="ttmp6", src1=k - 1, comment="wg_x %% %u: not the first work-group of a line" % k))
    module.add(SOrB32(dst=s0, src0=s0, src1=s1))
  shift = int(log2(bpe(kernel)))
  if shift:
    module.add(SLShiftLeftB32(dst=s1, shiftHex=shift, src=sgpr("StridesD+0")))
    module.add(SOrB32(dst=s1, src0=s1, src1=sgpr("AddressD+0")))
  else:
    module.add(SOrB32(dst=s1, src0=sgpr("StridesD+0"), src1=sgpr("AddressD+0")))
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
  """The ENTRY touch: ids from ttmp (WorkGroup0/1/2 hold nothing before the remap writes them), VGPRs
  cVgprBase.., NUM_ENTRY_SGPRS allocated SGPRs. Returns {"go", "ret", "module"}: the module goes behind an
  instruction that never falls through, and branches to ret."""
  go = Label(writer.labels.getNameInc("PGLW_Entry"), "")
  ret = Label(writer.labels.getNameInc("PGLW_EntryDone"), "")
  module = Module("PrefetchGL2Write entry")
  module.addComment1("PrefetchGL2Write: touch at entry (K <= DepthU), reached by branch only")
  module.add(go)
  batched = kernel["ProblemType"]["NumIndicesC"] > 2
  vOff, vZero = cVgprBase, cVgprBase + 1
  with writer.allocTmpSgpr(NUM_ENTRY_SGPRS, alignment=2, tag="PrefetchGL2Write entry") as tmp:
    base, t, cols, mask = tmp.idx, tmp.idx + 2, tmp.idx + 6, tmp.idx + 7
    _skipUnlessPlainStore(module, writer, kernel, t, ret, argTypeRawSgpr=argTypeRawSgpr)
    _skipUnlessClusterShape(module, kernel, clusterIdSgpr, t, ret)
    wg0 = GL2EntryPrefetch.entryWorkGroup(module, kernel, 0, "WorkGroup0", t)
    if kernel["ClusterDim"][1] == 1:
      module.add(SAndB32(dst=sgpr("WorkGroup1"), src0=hex(0xffff), src1="ttmp7", comment="WorkGroup1 = cluster_y"))
      wg1 = sgpr("WorkGroup1")
    else:
      wg1 = GL2EntryPrefetch.entryWorkGroup(module, kernel, 1, "WorkGroup1", "WorkGroup2")
    wg2 = None
    if batched:
      module.add(SLShiftRightB32(dst=sgpr("WorkGroup2"), shiftHex=16, src="ttmp7", comment="WorkGroup2 = cluster_z"))
      wg2 = sgpr("WorkGroup2")
    # The lanes' column offsets as soon as the LDD bytes are known: the SALU of the plan hides the multiply.
    _plan(module, kernel, (wg0, wg1, wg2), base, cols, t, ret,
          lddReady=lambda m: _offsets(m, kernel, vOff, vZero, t + 1))
    if numPasses(kernel) > 1:
      module.add(SMulI32(dst=sgpr(t + 1), src0=sgpr(t + 1), src1=kernel["NumThreads"], comment="bytes per pass"))
    # WaveIdx is set ahead of the ENTRY test: the column of lane 0 of the wave without a VALU round trip.
    module.add(SLShiftLeftB32(dst=sgpr(t), shiftHex=int(log2(kernel["WavefrontSize"])), src=sgpr("WaveIdx"),
                              comment="column of lane 0 of the wave"))
    for p in range(numPasses(kernel)):
      if p:
        _nextPass(module, base, t + 1)
      _laneMask(module, kernel, mask, cols, t, t + 2, p)
      _atomic(module, kernel, base, mask, vOff, vZero, p)
    module.add(SMovB32(dst=EXEC(), src=-1, comment="all lanes"))
  module.add(SBranch(labelName=ret.getLabelName(), comment="back"))
  return {"go": go, "ret": ret, "module": module}
