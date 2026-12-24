# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PrefetchGL2Entry: GL2 prefetch of a work-group's first A/B K-tiles on gfx1250.

  -1  auto (AUTO, the default), an input only: resolve() turns it into 1 where it pays (autoRule): a kernel of a
      measured problem type (autoKind; on only for the types measured on gfx1250, others are added once measured) that
      supports the block (rejectReason); else into 0, no reject.
   0  off.
   1  on, rejected where unsupported (rejectReason), which includes kernels without clusters, persistent kernels and a
      compile-time GSU > 1: the block has no benefit there now (a later optimization may take them). Auto mode
      generates the same code: it only decides where 1 goes.
A gfx1250 kernel name carries PGLE1 when the block is on (Naming.py); a kernel without it keeps its name.

Besides the guards below, a work-group prefetches A only when its cluster is one of the first PREFETCH_OWNER_CLUSTERS
along N and B only when it is one of the first along M, the MX scales when it prefetches A or B, and nothing for a
runtime GSU other than 1.

One non-speculative global_prefetch_b8 (TH_LOAD_NT, SCOPE_SE) per GlobalPrefetchSize chunk of the first one
or two DepthU K-tiles of the work-group's rows of A and B, so that the first tensor loads find them in GL2.
A prefetch holds XCNT until its address is translated. The block goes after the last S_GETREG, S_SETREG, SMEM,
s_sendmsg_rtn and DS ahead of the first tensor load, taken to wait for XCNT == 0 (with XNACK replay in single-group
mode every non-memory instruction waits for it: Gfx1250XnackHazardPass in StinkyTofu):

  ENTRY       cluster kernels whose ids are final after the cluster remap (idsFinalAtEntry): right after
              the cluster_id s_getreg, with the ids from ttmp6/7/9 and the compile-time ClusterDim, the idle
              C VGPRs and the remap's SGPRs. The "Disable WMMA arb stall" s_setreg moves to ShadowInitStart.
  AFTER_NOOP  the same kernels when the block cannot go at entry (subtile body, an operand not preloaded,
              too few C VGPRs or SGPRs) and they issue the TDMStoreInst LDS no-op atomic: after it.
  AFTER_TILE  the other kernels (the cluster remap, grouped GEMMs, a space-filling order): after graWorkGroup.

A K-tile of a tensor is a set of rows of ld bytes: for a K-contiguous tensor (A of Alik, B of Bljk) the
work-group's MacroTile rows, DepthU elements each, for an M / N-contiguous one (A of Ailk, B of Bjlk) DepthU
rows of K, MacroTile elements each. A work-group whose tile of A or B starts past the matrix prefetches nothing (the
work-groups inside the matrix prefetch its other tile). A K-contiguous tensor's SADDR points at the first K-tile's first
byte of the tile's first row; its lanes' rows are clamped to the matrix's last row and their chunks to the row's last
byte; K-tile 1 is the instruction offset of one row of DepthU elements, its chunks clamped again. An M / N-contiguous
tensor adds the
64-bit byte offset T of the tile's first element to the SADDR, so the lane offsets count from the tile: lanes are
clamped with v_med3_i32 to [0, L], L = min(E - T, 2^31 - 1), E = (rows - 1) * ld + row bytes - 1 with the rows
and the row bytes of the whole matrix, and a T past E skips the tensor (E comes out short for rows of 2^31 bytes or
more); K-tile 1 moves the SADDR by DepthU rows and clamps the lanes again. Rows past MAX_PASSES passes of the
work-group's lanes are not prefetched.
The ld bytes are 32-bit and the row multiply 24-bit: past them the lanes reach other lines of the matrix, never
outside it.
F4 holds two elements a byte: ld / 2 and ceil(elements / 2) bytes; an odd ld skips the tensor (its rows start inside
a byte). The MX scales MXSA / MXSB (InMemorySwizzle) are one more tensor each: per K group of MatrixInstK elements
ceil(Size / MXBlockFree) scale rows of MatrixInstK / MXBlock bytes; per K group of the K-tile one lane per line of
the tile's scale rows, clamped the same way to E = ceil(K / MatrixInstK) * pitch - 1 of the batch's scales.
Skipped at runtime when the kernel arguments do not hold A and B of the work-group's GEMM (pointer arrays,
ArgType 3; any ArgType other than 0 outside grouped GEMMs), when the host may pass a null A or B (K == 0,
alpha == 0 unless alpha is a device scalar), and for a runtime GSU other than 1.
"""

from contextlib import contextmanager
from math import ceil, log2

from rocisa.code import Label, Module
from rocisa.container import GLOBALModifiers, sgpr, vgpr
from rocisa.enum import CacheScope, TemporalHint

from ..Common import clusterEnabled
from ..Common.MxScaleLayout import mxFreeTile, mxTdmTileM
from ..Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar
from ..ExecutionPolicy import isPersistent
from rocisa.instruction import GlobalPrefetchB8, SAddCU32, SAddI32, SAddU32, SAndB32, SBfeU32, SBitcmp1B32, \
    SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SCmpGeU32, SCmpGtU32, SCmpLgU32, SCSelectB32, SLShiftLeft1AddU32, \
    SLShiftLeft2AddU32, \
    SLShiftLeft3AddU32, SLShiftLeft4AddU32, SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SLShiftRightB64, \
    SMaxI32, SMinU32, SMovB32, SMulHIU32, SMulI32, SOrB32, SSubBU32, SSubU32, VAddU32, VAndB32, \
    VLShiftLeftB32, VLShiftRightB32, VMadU32U24, VMed3I32, VMinI32, VMulU32U24, VSubU32
from .WorkGroupMappingAlgos import clusterRemapEnabled

ENTRY = "Entry"
AFTER_NOOP = "AfterNoop"
AFTER_TILE = "AfterTile"

# PrefetchGL2Entry=-1, an input only: resolve() turns it into 1 or 0 per kernel (autoRule).
AUTO = -1
# The problem types auto mode takes (autoKind): the measured ones on gfx1250 where the block pays; others are added
# here once measured. MXF4 TN ("mxf4") was measured with a block that ran for K <= DepthU only: it gained there, but
# its kernels ran slower for K > DepthU, so it is left out.
AUTO_KINDS = ("bf16",)
# The work-groups that prefetch a line of A are the ones of the first PREFETCH_OWNER_CLUSTERS clusters along N
# (cluster_y), those of B the ones of the first PREFETCH_OWNER_CLUSTERS along M (cluster_x); the others use the lines
# from GL2. A line has to be in each GL2 that serves a reader, and the clusters are dispatched in turn to the 8 XCCs
# (4 to a GL2), so 8 consecutive clusters along a row or a column reach every XCC its other clusters run on. More would
# prefetch the same lines again: with all work-groups prefetching, long skinny shapes ran slower.
PREFETCH_OWNER_CLUSTERS = 8

# The second K-tile (numTiles) is prefetched for narrow tiles of little work: a MacroTile0 of at most
# SECOND_KTILE_MAX_MT0 and a K-tile (MacroTile0 * MacroTile1 * DepthU) of at most SECOND_KTILE_MAX_WORK. Its tensor load
# is issued at the start too but is not used before the first K-tile is computed: with much work per K-tile it arrives
# in time by itself and a prefetch only adds requests, with little work it needs one. This is inferred and fits the
# measurements, and the work is not the only factor. Measured on gfx1250, BF16 TN, DepthU >= 128, 26 sizes (70 to 620
# tiles, one of 7,482): with both bounds one size is misjudged (MT160x224x128, 0.3 %). The work alone takes
# MT256x128x128, which loses 1.2 to 5.2 %; MacroTile0 alone takes MT128x160x256, which loses 2.5 %. At run time it is
# issued for every K > DepthU, with no upper bound on K. Against skipping it past four K-tiles, measured on gfx1250 for
# the kernels these bounds take: the 4 tuned sizes gained 0.6 % on average (worst -0.7 %); synthetic K gained 1.3 % on
# average on problems of 240 tiles and 0.2 % on problems of 1,024 tiles (worst size -5.0 %).
SECOND_KTILE_MAX_MT0 = 128
SECOND_KTILE_MAX_WORK = 1 << 22

# Cap on the prefetch instructions per tensor and K-tile.
MAX_PASSES = 16
# global_prefetch_b8 takes a signed 24-bit instruction offset.
MAX_INST_OFFSET = (1 << 23) - 1
# SGPRs the block takes at ENTRY, where it borrows them from the cluster remap, and at most the even-aligned SGPRs it
# allocates there besides (entryPairSgprs): the SADDR pairs of A and B.
NUM_ENTRY_SGPRS = 5
NUM_ENTRY_PAIR_SGPRS = 4
# SGPRs of the block anywhere else: the two SADDR pairs, then the others.
NUM_SGPRS = NUM_ENTRY_SGPRS + NUM_ENTRY_PAIR_SGPRS
# IndexAssignmentsA / B of the layouts the block addresses, with whether K is the contiguous index.
_LAYOUTS = {"A": {(3, 0, 2): True, (0, 3, 2): False}, "B": {(3, 1, 2): True, (1, 3, 2): False}}
# The MX scale layout the block addresses, the one the tensor loads read (Components/GL2Prefetch.py has the same
# model): per group of MatrixInstK K elements, ceil(Size / MXBlockFree) scale rows of mxUnit = MatrixInstK / MXBlock
# one-byte scales.
_MX_SCALE_FORMAT = "InMemorySwizzle"
# (s0 << n) + s1 for n = 1..4.
_LSHL_ADD = {1: SLShiftLeft1AddU32, 2: SLShiftLeft2AddU32, 3: SLShiftLeft3AddU32, 4: SLShiftLeft4AddU32}


def rejectReason(state, isa, lineBytes):
  """Why PrefetchGL2Entry=1 cannot be generated, or None. lineBytes: GlobalPrefetchSize."""
  pt = state["ProblemType"]
  if tuple(isa) != (12, 5, 0):
    return "PrefetchGL2Entry requires gfx1250"
  # The block has no benefit now in these kernels; a later optimization may take them.
  if not clusterEnabled(state["ClusterDim"]):
    return "PrefetchGL2Entry requires clusters of more than one work-group"
  if isPersistent(state):
    return "PrefetchGL2Entry does not support persistent kernels"
  if state["GlobalSplitU"] > 1:
    return "PrefetchGL2Entry does not support a compile-time GlobalSplitU > 1: the block skips a GSU other than 1"
  if not (state["enableTDMA"] and state["enableTDMB"]):
    return "PrefetchGL2Entry requires tensor loads of A and B: it goes after the last XCNT wait before the first one"
  # The block addresses a DepthU x MacroTile tile of a matrix with one contiguous index, K or M / N, and one
  # batch index: A[K, M, batch] or A[M, K, batch], B[K, N, batch] or B[N, K, batch].
  if tuple(pt["IndexAssignmentsA"]) not in _LAYOUTS["A"] or tuple(pt["IndexAssignmentsB"]) not in _LAYOUTS["B"] \
      or pt["UseInitialStridesAB"] or pt["SwizzleTensorA"] or pt["SwizzleTensorB"]:
    return "PrefetchGL2Entry supports unswizzled A and B with one batch index (Alik / Ailk, Bljk / Bjlk) only"
  if pt["Sparse"]:
    return "PrefetchGL2Entry does not support Sparse"
  for tc in "AB":
    if pt["DataType%s" % tc].numBytes() not in (0.5, 1, 2, 4, 8):
      return "PrefetchGL2Entry requires %s elements of 1/2, 1, 2, 4 or 8 bytes" % tc
    if _tensorPlan(state, tc, lineBytes)["spr"] > state["NumThreads"]:
      return "PrefetchGL2Entry covers a K-tile row of %s in one pass: DepthU (K-contiguous) or MacroTile " \
             "(M / N-contiguous) too large for NumThreads" % tc
  for tc in scaleTensors(state):
    reason = _scaleRejectReason(state, tc, lineBytes)
    if reason:
      return reason
  if pt["Batched"] and not pt["StridedBatched"]:
    return "PrefetchGL2Entry does not support StridedBatched=False: A and B are pointer arrays"
  if not pt["SupportUserArgs"]:
    return "PrefetchGL2Entry requires SupportUserArgs: its ArgType guard reads the ArgType sgpr"
  cdt = pt["ComputeDataType"]
  if not (cdt.isSingle() or cdt.isHalf() or cdt.isBFloat16() or cdt.isDouble() or cdt.isInt32()):
    return "PrefetchGL2Entry: the alpha == 0 guard takes a real f32, f16, bf16, f64 or i32 alpha only"
  if pt.get("FusedA2A", "") == "A2AGemm":
    return "PrefetchGL2Entry does not support FusedA2A=A2AGemm: the all-to-all writes A during the kernel"
  return None


def autoKind(state):
  """The measured problem type of PrefetchGL2Entry=-1, or None (off): auto mode is on only for the types of AUTO_KINDS,
  measured on gfx1250, others are added there once measured. TN only (K-contiguous A and B), then "bf16": BF16 A and B
  without MX scales; "mxf4": F4 A and B with MX scales (measured, not in AUTO_KINDS). Fused all-to-all and subtile
  kernels were not measured: off."""
  if not (kContiguous(state, "A") and kContiguous(state, "B")):
    return None
  pt = state["ProblemType"]
  if pt.get("FusedA2A", "Disabled") != "Disabled" or state.get("UseSubtileImpl"):
    return None
  a, b, scales = pt["DataTypeA"], pt["DataTypeB"], scaleTensors(state)
  if not scales and a.isBFloat16() and b.isBFloat16():
    return "bf16"
  if scales and a.isFloat4() and b.isFloat4():
    return "mxf4"
  return None


def autoRule(state, isa, lineBytes):
  """PrefetchGL2Entry=-1 generates the block: a measured problem type (autoKind) that supports it (rejectReason).
  lineBytes: GlobalPrefetchSize."""
  return autoKind(state) in AUTO_KINDS and rejectReason(state, isa, lineBytes) is None


def resolvable(state):
  """The state holds the derived parameters autoRule reads (a logic file's solution, which the library build derives
  again), so a name can be resolved from it as it is (Naming)."""
  return state.get("DepthU", 0) > 0 and all(k in state for k in ("enableTDMA", "enableTDMB", "NumThreads",
                                                                    "MacroTile0", "MacroTile1"))


def resolve(state, isa, lineBytes):
  """Resolves the input PrefetchGL2Entry of a solution whose DepthU is final: -1 (AUTO) becomes 1 where autoRule takes
  the kernel, else 0. Returns why the solution cannot be generated (1 where unsupported: rejectReason; a value other
  than -1, 0 and 1), or None. lineBytes: GlobalPrefetchSize."""
  value = state["PrefetchGL2Entry"]
  if value == AUTO:
    state["PrefetchGL2Entry"] = 1 if autoRule(state, isa, lineBytes) else 0
  elif value == 1:
    return rejectReason(state, isa, lineBytes)
  elif value != 0:
    return "PrefetchGL2Entry takes -1 (auto), 0 (off) or 1 (on), not %s" % (value,)
  return None


def idsFinalAtEntry(kernel):
  """The work-group ids of a kernel with the block (clusters, not persistent, no StaggerU code: KernelWriter's
  staggerUCode) are final after the cluster_id s_getreg unless the cluster remap or a space-filling order sets them
  later, so a block at entry can derive them from ttmp (WorkGroup1 for a GSU of 1, see hasRuntimeGSU). A grouped GEMM
  finds its GEMM and its arguments later."""
  return not clusterRemapEnabled(kernel) and not len(kernel["SpaceFillingAlgo"]) \
      and kernel["ProblemType"]["FusedA2A"] != "GemmA2A" and not kernel["ProblemType"]["GroupedGemm"]


def hasRuntimeGSU(kernel):
  """The kernel splits WorkGroup1 by the runtime GSU in graWorkGroup (Components/GSU.py)."""
  return kernel["GlobalSplitU"] > 0 or kernel["GlobalSplitU"] == -1


def placement(kernel, isTensorLoadNoopAtomic, entryAllowed):
  """Where the block goes, or None when PrefetchGL2Entry is off. entryAllowed: the arb-stall s_setreg can
  move behind the first tensor load."""
  if kernel["PrefetchGL2Entry"] != 1:
    return None
  if not idsFinalAtEntry(kernel):
    return AFTER_TILE
  return ENTRY if entryAllowed else deferredPlacement(isTensorLoadNoopAtomic)


def deferredPlacement(isTensorLoadNoopAtomic):
  """Where a block with final ids at entry goes when it cannot be emitted there."""
  return AFTER_NOOP if isTensorLoadNoopAtomic else AFTER_TILE


def kContiguous(kernel, tc):
  """K is the contiguous index of the tensor (A of Alik, B of Bljk); else M / N is (A of Ailk, B of Bjlk)."""
  return _LAYOUTS[tc].get(tuple(kernel["ProblemType"]["IndexAssignments%s" % tc]), True)


def _tensorPlan(kernel, tc, lineBytes):
  """Lane layout of one tensor's K-tile: chunk bytes, chunks per row (a power of two), rows per pass, passes.
  A row is DepthU elements of a K-contiguous tensor, MacroTile elements of an M / N-contiguous one."""
  bpe = kernel["ProblemType"]["DataType%s" % tc].numBytes()
  bpe = int(bpe) if bpe >= 1 else bpe
  mt = kernel["MacroTile%s" % ("0" if tc == "A" else "1")]
  kContig = kContiguous(kernel, tc)
  rowBytes = int((kernel["DepthU"] if kContig else mt) * bpe)
  tileRows = mt if kContig else kernel["DepthU"]
  chunk = min(rowBytes, lineBytes)
  spr = 1 << (ceil(rowBytes / chunk) - 1).bit_length()
  rowsPerPass = max(kernel["NumThreads"] // spr, 1)
  passes = min(MAX_PASSES, ceil(tileRows / rowsPerPass))
  return {"bpe": bpe, "rowBytes": rowBytes, "chunk": chunk, "spr": spr, "rowsPerPass": rowsPerPass,
          "mt": mt, "kContig": kContig, "tileRows": tileRows, "passes": passes, "lineBytes": lineBytes}


def numTiles(kernel, lineBytes):
  """K-tiles prefetched, decided when the kernel is generated: 2 for PrefetchGlobalRead >= 2, a MacroTile0 of at most
  SECOND_KTILE_MAX_MT0, a K-tile of at most SECOND_KTILE_MAX_WORK (MacroTile0 * MacroTile1 * DepthU) and a DepthU of at
  least a line (lineBytes) of A and of B (a shorter K-tile 1 starts in K-tile 0's lines), else 1. The second is issued
  for every K > DepthU; a K-contiguous tensor reaches it by the instruction offset of one row of DepthU elements."""
  rowBytes = {tc: kernel["DepthU"] * kernel["ProblemType"]["DataType%s" % tc].numBytes() for tc in "AB"}
  work = kernel["MacroTile0"] * kernel["MacroTile1"] * kernel["DepthU"]
  return 2 if kernel["PrefetchGlobalRead"] >= 2 and kernel["MacroTile0"] <= SECOND_KTILE_MAX_MT0 \
      and work <= SECOND_KTILE_MAX_WORK \
      and all(lineBytes <= r for r in rowBytes.values()) \
      and all(int(r) <= MAX_INST_OFFSET for tc, r in rowBytes.items() if kContiguous(kernel, tc)) else 1


def _kSplit(kernel, plan):
  """A K-contiguous tensor whose rows take more than one lane and that prefetches K-tile 1: K-tile 1 has its own lane
  offsets (its chunks are clamped to the row's end apart from K-tile 0's)."""
  return plan["kContig"] and plan["spr"] > 1 and numTiles(kernel, plan["lineBytes"]) == 2


def numVgprs(kernel, lineBytes, inPlaceK1=False):
  """The lane layout (2: row, chunk); one VGPR for the chunks of K-tile 1 of the _kSplit tensors (inPlaceK1: their
  distance from K-tile 0's), which the lane offset of the M / N-contiguous tensors and the MX scales reuses; per pass
  of a K-contiguous tensor one address, two for a _kSplit tensor unless inPlaceK1 (K-tile 1 then moves K-tile 0's
  addresses); per pass of an M / N-contiguous tensor one address; one address per MX scale tensor."""
  plans = [_tensorPlan(kernel, tc, lineBytes) for tc in "AB"]
  shared = any(_kSplit(kernel, p) or not p["kContig"] for p in plans) or bool(scaleTensors(kernel))
  return 2 + shared + len(scaleTensors(kernel)) \
      + sum(p["passes"] * (2 if _kSplit(kernel, p) and not inPlaceK1 else 1) for p in plans)


def _hoisted(kernel, lineBytes, sequential):
  """A and B both K-contiguous, of one element size (not F4): their addresses go ahead of the guard, unless sequential.
  (B takes A's lane layout and chunk limits; of another element size it would compute them again over K-tile 1's chunks,
  which A's in-place K-tile 1 reads after the guard.)"""
  plans = [_tensorPlan(kernel, tc, lineBytes) for tc in "AB"]
  return not sequential and all(p["kContig"] and p["bpe"] >= 1 for p in plans) and plans[0]["bpe"] == plans[1]["bpe"]


def entryPairSgprs(kernel, lineBytes, sequential):
  """Even-aligned SGPRs of the block at ENTRY besides NUM_ENTRY_SGPRS: two SADDR pairs for A and B computed ahead of the
  guard, an M / N-contiguous tensor or MX scales; else one (one tensor after the other)."""
  twoPairs = _hoisted(kernel, lineBytes, sequential) or scaleTensors(kernel) \
      or not all(kContiguous(kernel, tc) for tc in "AB")
  return 4 if twoPairs else 2


def entryVariants(kernel, lineBytes):
  """The block's variants at ENTRY by preference, as (inPlaceK1, sequential, VGPRs, entryPairSgprs): K-tile 1's
  addresses apart and A and B ahead of the guard; K-tile 1 in place (fewer VGPRs); and A then B behind the guard with
  one SADDR pair (fewer SGPRs). The last takes no more VGPRs or SGPRs than the block before it took."""
  return [(inPlace, seq, numVgprs(kernel, lineBytes, inPlace), entryPairSgprs(kernel, lineBytes, seq))
          for inPlace, seq in ((False, False), (True, False), (True, True))]


def scaleTensors(kernel):
  """The MX scale tensors of the kernel: MXSA for an MX A, MXSB for an MX B."""
  pt = kernel["ProblemType"]
  return [tc for tc in ("MXSA", "MXSB") if pt.get("MXBlock%s" % tc[-1], 0)]


def _scalePlan(kernel, tc, lineBytes):
  """K-tile of a scale tensor: gpt K groups of MatrixInstK, each holding the tile's rows scale rows of mxUnit bytes
  in one range of rangeBytes; one lane per chunk of a group (cpg per group, a power of two: one more than the range
  needs for a start inside a line), lanes in all."""
  pt = kernel["ProblemType"]
  mxUnit = kernel["MatrixInstK"] // pt["MXBlock%s" % tc[-1]]
  mxTile = mxFreeTile(kernel, tc)
  mt = kernel["MacroTile%s" % ("0" if tc == "MXSA" else "1")]
  rows = mxTdmTileM(mt, mxTile)
  rangeBytes = rows * mxUnit
  gpt = max(kernel["DepthU"] // kernel["MatrixInstK"], 1)
  cpg = 1 << ceil(rangeBytes / lineBytes).bit_length()
  return {"mxUnit": mxUnit, "mxTile": mxTile, "mt": mt, "rows": rows, "rangeBytes": rangeBytes, "gpt": gpt,
          "cpg": cpg, "lanes": gpt * cpg}


def _scaleRejectReason(kernel, tc, lineBytes):
  pt = kernel["ProblemType"]
  if kernel.get("MXScaleFormat") != _MX_SCALE_FORMAT:
    return "PrefetchGL2Entry addresses MX scales of MXScaleFormat InMemorySwizzle only"
  if pt["DataType%s" % tc].numBytes() != 1:
    return "PrefetchGL2Entry requires one-byte MX scales"
  mik, block = kernel["MatrixInstK"], pt["MXBlock%s" % tc[-1]]
  if mik % block or kernel["DepthU"] % mik or mik & (mik - 1):
    return "PrefetchGL2Entry requires MatrixInstK, a power of two, to be a multiple of MXBlock and to divide DepthU"
  mxTile = mxFreeTile(kernel, tc)
  if mxTile & (mxTile - 1):
    return "PrefetchGL2Entry requires a power-of-two MXBlockFree"
  if _scalePlan(kernel, tc, lineBytes)["lanes"] > kernel["NumThreads"]:
    return "PrefetchGL2Entry covers the K-tile of %s in one pass: too many scale lines for NumThreads" % tc
  return None


@contextmanager
def sgprTemps(writer, num, base=None):
  """First of num consecutive temporary SGPRs: base (borrowed: dead at the block), else allocated, even."""
  if base is not None:
    yield base
  else:
    with writer.allocTmpSgpr(num, alignment=2, tag="PrefetchGL2Entry") as tmp:
      yield tmp.idx


def skipUnlessArgsHoldAB(module, kernel, done, sTmp, argTypeRawSgpr=None):
  """Branch to done unless AddressA/B, the sizes and the strides hold A and B of the work-group's GEMM.

  ArgType 3 (POINTER_ARRAY) passes arrays of pointers. A grouped GEMM has reloaded the arguments of its GEMM
  (ArgType 1 and 2) by the tile setup; any other kernel sees ArgType 1 or 2 only from a grouped launch, so it
  skips them too. argTypeRawSgpr: the raw ArgType, at entry.
  """
  if argTypeRawSgpr is not None:
    module.add(SCmpLgU32(src0=sgpr(argTypeRawSgpr), src1=0, comment="ArgType != 0: skip"))
  elif kernel["ProblemType"]["GroupedGemm"]:
    module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("ArgType"), src1=hex(0xff), comment="ArgType"))
    module.add(SCmpEQU32(src0=sgpr(sTmp), src1=3, comment="ArgType 3 (pointer arrays): skip"))
  else:
    module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("ArgType"), src1=hex(0xff), comment="ArgType != 0: skip"))
  module.add(SCBranchSCC1(labelName=done.getLabelName()))


def deviceScalarAlphaBit(writer, kernel):
  """ArgType bit 9 marks a device scalar alpha (KernelWriterAssembly.loadDeviceScalarAlpha)."""
  return scaleAlphaSupportsDeviceScalar(kernel["ProblemType"]["UseScaleAlphaVec"]) \
      and not getattr(writer.states, "pureGemmArgBit", False)


def entryWorkGroup(module, kernel, idx, sDst, sTmp):
  """WorkGroup<idx> (0 or 1) as the cluster remap sets it, from ttmp9 (cluster_x), ttmp7[15:0] (cluster_y),
  ttmp6 (wg_x, wg_y) and the compile-time ClusterDim. Returns its operand."""
  size = kernel["ClusterDim"][idx]
  cluster = "ttmp9"
  if idx == 1:
    # ttmp7[31:16] is cluster_z, the batch.
    module.add(SAndB32(dst=sgpr(sTmp), src0=hex(0xffff), src1="ttmp7", comment="cluster_y"))
    cluster = sgpr(sTmp)
  if size == 1:
    return cluster
  if idx == 0:
    module.add(SAndB32(dst=sgpr(sDst), src0="ttmp6", src1=hex(0xf), comment="wg_x"))
  else:
    module.add(SBfeU32(dst=sgpr(sDst), src0="ttmp6", src1=hex((4 << 16) | 4), comment="wg_y"))
  shift = size.bit_length() - 1
  if size == 1 << shift and shift in _LSHL_ADD:
    module.add(_LSHL_ADD[shift](dst=sgpr(sDst), src0=cluster, src1=sgpr(sDst),
                                comment="WorkGroup%u = cluster * %u + wg" % (idx, size)))
  else:
    module.add(SMulI32(dst=sgpr(sTmp), src0=cluster, src1=size, comment="cluster * %u" % size))
    module.add(SAddU32(dst=sgpr(sDst), src0=sgpr(sTmp), src1=sgpr(sDst), comment="WorkGroup%u" % idx))
  return sgpr(sDst)


def extent(module, sDst, sHi, sTmp, rows, ldBytes, rowSgpr, bpeShift):
  """(sDst, sHi) = E = (rows - 1) * ld bytes + max(row bytes - 1, 0), 64-bit: the last byte of the matrix (short for
  rows of 2^31 bytes or more: the max is signed). rows, rowSgpr: the sgprs of the matrix's row count and of its
  elements per row. Clobbers sTmp."""
  module.add(SAddI32(dst=sgpr(sDst), src0=sgpr(rows), src1=-1, comment="rows - 1"))
  module.add(SMulHIU32(dst=sgpr(sHi), src0=sgpr(sDst), src1=ldBytes))
  module.add(SMulI32(dst=sgpr(sDst), src0=sgpr(sDst), src1=ldBytes, comment="* ld bytes"))
  if bpeShift > 0:
    module.add(_LSHL_ADD[bpeShift](dst=sgpr(sTmp), src0=sgpr(rowSgpr), src1=-1, comment="row bytes - 1"))
  elif bpeShift < 0:
    # Two elements a byte: ceil(elements / 2) bytes.
    module.add(SAddU32(dst=sgpr(sTmp), src0=sgpr(rowSgpr), src1=1))
    module.add(SLShiftRightB32(dst=sgpr(sTmp), shiftHex=1, src=sgpr(sTmp), comment="row bytes"))
    module.add(SAddI32(dst=sgpr(sTmp), src0=sgpr(sTmp), src1=-1, comment="row bytes - 1"))
  else:
    module.add(SAddI32(dst=sgpr(sTmp), src0=sgpr(rowSgpr), src1=-1, comment="row bytes - 1"))
  module.add(SMaxI32(dst=sgpr(sTmp), src0=sgpr(sTmp), src1=0))
  module.add(SAddU32(dst=sgpr(sDst), src0=sgpr(sDst), src1=sgpr(sTmp)))
  module.add(SAddCU32(dst=sgpr(sHi), src0=sgpr(sHi), src1=0, comment="E, 64-bit"))


def limit(module, sLim, sHi, comment):
  """sLim = min(D, 2^31 - 1) for the 64-bit D = (sLim, sHi) >= 0: a positive limit for v_med3_i32."""
  module.add(SCmpLgU32(src0=sgpr(sHi), src1=0))
  module.add(SCSelectB32(dst=sgpr(sLim), src0=hex(0x7fffffff), src1=sgpr(sLim), comment="saturate at 2^31 - 1"))
  module.add(SMinU32(dst=sgpr(sLim), src0=sgpr(sLim), src1=hex(0x7fffffff), comment=comment))


def laneLayout(module, vRow, vChunk, spr, chunk):
  """vRow = Serial / spr, vChunk = (Serial % spr) * chunk bytes; nothing for spr == 1 (the row is Serial)."""
  if spr > 1:
    module.add(VAndB32(dst=vgpr(vChunk), src0=spr - 1, src1=vgpr("Serial"), comment="chunk of the row"))
    module.add(VLShiftRightB32(dst=vgpr(vRow), shiftHex=int(log2(spr)), src=vgpr("Serial"),
                               comment="row = serial / chunks per row"))
    module.add(VLShiftLeftB32(dst=vgpr(vChunk), shiftHex=int(log2(chunk)), src=vgpr(vChunk),
                              comment="chunk byte offset"))


def _ownerTest(module, kernel, entry, idx, sTmp):
  """SCC = 1 when the work-group's cluster along idx (0: x, B's prefetchers; 1: y, A's) is not among the first
  PREFETCH_OWNER_CLUSTERS: at ENTRY from ttmp9 (cluster_x) or ttmp7[15:0] (cluster_y), else from the final WorkGroup<idx>,
  whose cluster is WorkGroup<idx> / ClusterDim[idx] (no division: WorkGroup<idx> >= PREFETCH_OWNER_CLUSTERS *
  ClusterDim)."""
  n = PREFETCH_OWNER_CLUSTERS
  tc = "BA"[idx]
  if entry:
    if idx == 0:
      module.add(SCmpGtU32(src0="ttmp9", src1=n - 1, comment="cluster_x >= %u: does not prefetch %s" % (n, tc)))
    else:
      module.add(SAndB32(dst=sgpr(sTmp), src0="ttmp7", src1=hex(0xffff & ~(n - 1)),
                         comment="cluster_y >= %u: does not prefetch %s" % (n, tc)))
  else:
    module.add(SCmpGeU32(src0=sgpr("WorkGroup%u" % idx), src1=n * kernel["ClusterDim"][idx],
                         comment="cluster_%s >= %u: does not prefetch %s" % ("xy"[idx], n, tc)))


def _ownerBranch(module, writer, kernel, entry, tc, sTmp, label=None):
  """A branch past tensor tc's prefetches for a work-group that does not prefetch it (_ownerTest); returns the label to
  place after them (label: an existing one)."""
  label = label or Label(writer.labels.getNameInc("PGLE_Not%s" % tc), "")
  _ownerTest(module, kernel, entry, 1 if tc == "A" else 0, sTmp)
  module.add(SCBranchSCC1(labelName=label.getLabelName(), comment="does not prefetch %s" % tc))
  return label


def _frontSkips(module, writer, kernel, where, t, done):
  """The skips ahead of the block's address work, each a test and a branch to done: a work-group that prefetches
  neither A nor B (min(cluster_x, cluster_y) >= PREFETCH_OWNER_CLUSTERS); after the tile setup and the no-op atomic a
  runtime GSU > 1 (at ENTRY the guard tests it). t: the block's temporary SGPRs."""
  n = PREFETCH_OWNER_CLUSTERS
  if where == ENTRY:
    module.add(SAndB32(dst=sgpr(t[1]), src0=hex(0xffff), src1="ttmp7", comment="cluster_y"))
    module.add(SMinU32(dst=sgpr(t[1]), src0=sgpr(t[1]), src1="ttmp9", comment="min(cluster_x, cluster_y)"))
    module.add(SCmpGtU32(src0=sgpr(t[1]), src1=n - 1, comment="prefetches neither A nor B: skip"))
  else:
    cd0, cd1 = kernel["ClusterDim"]
    if cd0 == cd1:
      module.add(SMinU32(dst=sgpr(t[1]), src0=sgpr("WorkGroup0"), src1=sgpr("WorkGroup1"),
                         comment="min(WorkGroup0, WorkGroup1)"))
      module.add(SCmpGeU32(src0=sgpr(t[1]), src1=n * cd0, comment="prefetches neither A nor B: skip"))
    else:
      # no division: a ClusterDim need not be a power of two
      module.add(SCmpGeU32(src0=sgpr("WorkGroup0"), src1=n * cd0, comment="cluster_x >= %u" % n))
      module.add(SCSelectB32(dst=sgpr(t[1]), src0=sgpr("WorkGroup1"), src1=0, comment="WorkGroup1, else 0"))
      module.add(SCmpGeU32(src0=sgpr(t[1]), src1=n * cd1, comment="prefetches neither A nor B: skip"))
  module.add(SCBranchSCC1(labelName=done.getLabelName(), comment="skip"))
  if where != ENTRY and hasRuntimeGSU(kernel):
    width = int(writer.gsuMaskHex(kernel), 0).bit_length()
    module.add(SBfeU32(dst=sgpr(t[1]), src0=sgpr("GSU"), src1=hex(((width - 1) << 16) | 1), comment="GSU >> 1"))
    module.add(SCBranchSCC1(labelName=done.getLabelName(), comment="GSU > 1: skip"))


def _guard(module, writer, kernel, where, f, a, x, y, done, argTypeRawSgpr, ldChecks, sK):
  """One branch to done unless the block may prefetch: f collects the conditions that skip when not 0, a the ones that
  skip when 0. Skips: the kernel arguments do not hold A and B of the work-group's GEMM (ArgType 3 passes pointer
  arrays; a grouped GEMM reloads the arguments of its GEMM, ArgType 1 and 2, by the tile setup, and any other kernel
  sees 1 or 2 only from a grouped launch; argTypeRawSgpr: the raw ArgType, at entry); a runtime GSU > 1 at ENTRY (after
  the tile setup and the no-op atomic _frontSkips tests it); K == 0 or alpha == +-0, for which
  the host lets A or B be null (with a device scalar alpha the host passes A and B whenever K != 0, and the inline alpha
  is not the alpha);
  ldChecks: (ld sgpr, shift) whose ld >> shift != 0 skips (lane offsets of 2^31 bytes or more); sK: K, or 0 for a tile of
  A or B past the matrix. SALU only."""
  # f: not 0 skips.
  if argTypeRawSgpr is not None:
    fSrc = sgpr(argTypeRawSgpr)
  elif kernel["ProblemType"]["GroupedGemm"]:
    module.add(SAndB32(dst=sgpr(x), src0=sgpr("ArgType"), src1=hex(0xff), comment="ArgType"))
    module.add(SCmpEQU32(src0=sgpr(x), src1=3))
    module.add(SCSelectB32(dst=sgpr(f), src0=1, src1=0, comment="ArgType 3 (pointer arrays): skip"))
    fSrc = sgpr(f)
  else:
    module.add(SAndB32(dst=sgpr(f), src0=sgpr("ArgType"), src1=hex(0xff), comment="ArgType != 0: skip"))
    fSrc = sgpr(f)

  def orF(src, comment=""):
    nonlocal fSrc
    if argTypeRawSgpr is not None and fSrc.__str__() == sgpr(argTypeRawSgpr).__str__():
      comment = "ArgType != 0" + (" or " + comment if comment else ": skip")
    module.add(SOrB32(dst=sgpr(f), src0=fSrc, src1=src, comment=comment))
    fSrc = sgpr(f)

  if where == ENTRY and hasRuntimeGSU(kernel):
    width = int(writer.gsuMaskHex(kernel), 0).bit_length()
    module.add(SBfeU32(dst=sgpr(x), src0=sgpr("GSU"), src1=hex(((width - 1) << 16) | 1), comment="GSU >> 1"))
    orF(sgpr(x), "GSU > 1: skip")
  for ld, shift in ldChecks:
    module.add(SLShiftRightB32(dst=sgpr(x), shiftHex=shift, src=sgpr(ld)))
    orF(sgpr(x), "lane offsets of 2^31 bytes or more: skip")
  if fSrc.__str__() != sgpr(f).__str__():
    module.add(SMovB32(dst=sgpr(f), src=fSrc, comment="ArgType != 0: skip"))
  # a: 0 skips.
  cdt = kernel["ProblemType"]["ComputeDataType"]
  if cdt.isDouble():
    module.add(SAndB32(dst=sgpr(a), src0=sgpr("Alpha+1"), src1=hex(0x7fffffff), comment="|alpha| high"))
    module.add(SOrB32(dst=sgpr(a), src0=sgpr(a), src1=sgpr("Alpha+0"), comment="alpha"))
  elif cdt.isInt32():
    module.add(SMovB32(dst=sgpr(a), src=sgpr("Alpha"), comment="alpha"))
  else:
    # f32, f16 and bf16 compute types hold alpha as an f32.
    module.add(SAndB32(dst=sgpr(a), src0=sgpr("Alpha"), src1=hex(0x7fffffff), comment="|alpha|"))
  if deviceScalarAlphaBit(writer, kernel):
    module.add(SBitcmp1B32(src0=sgpr("ArgType"), src1=9, comment="device scalar alpha: A and B are passed"))
    module.add(SCSelectB32(dst=sgpr(a), src0=1, src1=sgpr(a)))
  module.add(SMinU32(dst=sgpr(a), src0=sgpr(a), src1=sgpr(sK), comment="K == 0, alpha == 0 or a tile past the matrix: skip"))
  module.add(SCmpEQU32(src0=sgpr(f), src1=0))
  module.add(SCSelectB32(dst=sgpr(a), src0=sgpr(a), src1=0))
  module.add(SCmpEQU32(src0=sgpr(a), src1=0))
  module.add(SCBranchSCC1(labelName=done.getLabelName(), comment="skip"))


def _rowEndBytes(module, sDst, bpeShift, kRem, comment):
  """sDst = the K bytes of a row from the first K-tile - 1 (K * bpe - 1; F4: ceil(K / 2) - 1). kRem: its K."""
  if bpeShift > 0:
    module.add(_LSHL_ADD[bpeShift](dst=sgpr(sDst), src0=kRem, src1=-1, comment=comment))
  elif bpeShift < 0:
    module.add(SAddU32(dst=sgpr(sDst), src0=kRem, src1=1))
    module.add(SLShiftRightB32(dst=sgpr(sDst), shiftHex=1, src=sgpr(sDst)))
    module.add(SAddI32(dst=sgpr(sDst), src0=sgpr(sDst), src1=-1, comment=comment))
  else:
    module.add(SAddI32(dst=sgpr(sDst), src0=kRem, src1=-1, comment=comment))


def gl2EntryPrefetch(writer, kernel, where, vgprBase=None, argTypeRawSgpr=None, sgprTmpBase=None, sgprPairBase=None,
                     inPlaceK1=False, sequential=False):
  """The prefetch block at `where`.

  vgprBase: first of numVgprs VGPRs that are dead here, or None to check them out of the pool.
  argTypeRawSgpr: the raw ArgType (ENTRY), else the named ArgType's low byte is tested.
  sgprTmpBase: at ENTRY, first of NUM_ENTRY_SGPRS SGPRs that are dead here; sgprPairBase: at ENTRY, first of
    entryPairSgprs even-aligned SGPRs that are dead here. Elsewhere both are None and NUM_SGPRS are allocated,
    even-aligned (the caller leaves the block out when they do not fit).
  inPlaceK1: K-tile 1 of a _kSplit tensor moves K-tile 0's addresses (numVgprs); sequential: A then B behind the guard,
    one SADDR pair for the K-contiguous tensors (entryPairSgprs). Both for ENTRY when the C VGPRs or the SGPRs are short
    (entryVariants).

  A work-group whose tile of A or B starts past the matrix (cluster padding) prefetches nothing: the guard skips it. A
  K-contiguous tensor clamps the lanes' rows to the matrix's last row and their chunks to the row's last byte
  (min(row, rows left - 1), min(chunk, K * bpe - 1)). With rows of more than one lane, K-tile 1 has its own lane offsets
  (its chunks clamped by K * bpe - 1 - DepthU * bpe). When A and B are both K-contiguous (and not F4) their
  lane offsets and SADDRs are computed ahead of the one guard branch, which the prefetches of K-tile 0 follow; K-tile 1
  of the K-contiguous tensors follows one more branch."""
  module = Module("PrefetchGL2Entry %s" % where)
  module.addComment1("PrefetchGL2Entry: GL2 prefetch of the work-group's first A/B K-tiles (%s)" % where)
  done = Label(writer.labels.getNameInc("PGLE_Done"), "")
  lineBytes = writer.states.regCaps["GlobalPrefetchSize"]
  du = kernel["DepthU"]
  tiles = numTiles(kernel, lineBytes)
  entry = where == ENTRY
  if not entry:
    # The block's first line elsewhere: its code is not scheduled with the tile setup ahead of it. At entry the
    # cluster_id s_getreg leads it.
    module.add(Label(writer.labels.getNameInc("PGLE_Begin_%s" % where), ""))
  # The block addresses the matrix of the work-group's batch: the layouts it takes have a batch index (_LAYOUTS).
  assert kernel["ProblemType"]["NumIndicesC"] > 2
  assert not entry or (sgprTmpBase is not None and sgprPairBase is not None and argTypeRawSgpr is not None)
  # The subtile body advances AddressA/B in place and keeps the bases in AddressA/BBase.
  address = "Address%s"
  if kernel["UseSubtileImpl"]:
    assert not entry and not kernel["PrefetchAcrossPersistent"]
    address = "Address%sBase"
  plans = {tc: _tensorPlan(kernel, tc, lineBytes) for tc in ("A", "B")}
  scales = scaleTensors(kernel)
  gm = GLOBALModifiers(scope=CacheScope.SCOPE_SE, th=TemporalHint.TH_NT)

  ownVgprs = vgprBase is None
  if ownVgprs:
    vgprBase = writer.vgprPool.checkOut(numVgprs(kernel, lineBytes), "PrefetchGL2Entry")
  vRow, vChunk = vgprBase, vgprBase + 1
  vNext = [vgprBase + 2]

  def newVgpr():
    vNext[0] += 1
    return vNext[0] - 1

  # K-tile 1's chunks (or their distance from K-tile 0's) are dead once K-tile 1 is issued, ahead of the M / N-contiguous
  # tensors' and the scales' lane offset.
  vC1 = vOff = newVgpr() if any(_kSplit(kernel, plans[tc]) or not plans[tc]["kContig"] for tc in "AB") or scales else None

  with sgprTemps(writer, NUM_SGPRS, sgprTmpBase if entry else None) as tmp:
    if entry:
      t = [sgprTmpBase + i for i in range(NUM_ENTRY_SGPRS)]
      pairs = [sgprPairBase, sgprPairBase + 2]
    else:
      pairs = [tmp, tmp + 2]
      t = [tmp + NUM_ENTRY_PAIR_SGPRS + i for i in range(NUM_ENTRY_SGPRS)]
    # t[0]: the batch at entry; t[1..3]: temporaries; t[4]: K, or 0 when the tile of A or B starts past the matrix (the
    # guard skips: its tiles are prefetched by the work-groups inside the matrix); pairs: the SADDRs of A and B.
    sK = t[4]
    batchReady = [not entry]
    batch = sgpr("WorkGroup2") if not entry else sgpr(t[0])

    def ensureBatch():
      if not batchReady[0]:
        # WorkGroup2 is cluster_z: the clusters are one work-group deep.
        module.add(SLShiftRightB32(dst=sgpr(t[0]), shiftHex=hex(0x10), src="ttmp7", comment="batch"))
        batchReady[0] = True

    _frontSkips(module, writer, kernel, where, t, done)

    layout = [None]
    climits = [None]
    hoist = _hoisted(kernel, lineBytes, sequential)
    # The source of the next tile check in kPrep (hoist): K for the first tensor, then sK.
    hoistK = [sgpr("SizesSum+0") if hoist else None]

    def setLayout(plan, raw=False):
      """vRow / vChunk of the plan's layout; raw: unclamped (kPrep clamps vChunk in place, climits)."""
      if (plan["spr"], plan["chunk"]) != layout[0] or (raw and climits[0] is not None):
        laneLayout(module, vRow, vChunk, plan["spr"], plan["chunk"])
        layout[0] = (plan["spr"], plan["chunk"])
        climits[0] = None

    def kPrep(tc, idx, pair, endLabel):
      """Lane offsets (K-tile 0, and K-tile 1 for _kSplit) and the SADDR of a K-contiguous tensor; returns the
      prefetch operands of its K-tiles 0 and 1. The SALU between the dependent VALU hides its latency."""
      plan = plans[tc]
      bpe, spr, rpp, rowBytes, mt = plan["bpe"], plan["spr"], plan["rowsPerPass"], plan["rowBytes"], plan["mt"]
      bpeShift = int(log2(bpe))
      ld, stride = "Strides%s+0" % tc, "Strides%s+1" % tc
      sFr, sLim, sLd = t[1], t[2], t[3]
      split = _kSplit(kernel, plan)
      setLayout(plan)
      if bpeShift > 0:
        module.add(SLShiftLeftB32(dst=sgpr(sLd), shiftHex=bpeShift, src=sgpr(ld), comment="ld%s bytes" % tc))
        ldBytes = sgpr(sLd)
      elif bpeShift < 0:
        module.add(SLShiftRightB32(dst=sgpr(sLd), shiftHex=1, src=sgpr(ld), comment="ld%s bytes" % tc))
        ldBytes = sgpr(sLd)
      else:
        ldBytes = sgpr(ld)
      # The tile's first row; the rows after it. Ahead of the guard (hoist) its borrow takes the work-group out (sK): a tile
      # past the matrix prefetches nothing, and its lanes and SADDR, not issued, may be anything.
      wg = entryWorkGroup(module, kernel, idx, sFr, sLim) if entry else sgpr("WorkGroup%u" % idx)
      if mt & (mt - 1):
        module.add(SMulI32(dst=sgpr(sFr), src0=wg, src1=mt, comment="first row of the tile"))
      else:
        module.add(SLShiftLeftB32(dst=sgpr(sFr), shiftHex=mt.bit_length() - 1, src=wg, comment="first row of the tile"))
      module.add(SAddI32(dst=sgpr(sLim), src0=sgpr("SizesFree+%u" % idx), src1=-1, comment="last row"))
      module.add(SSubU32(dst=sgpr(sLim), src0=sgpr(sLim), src1=sgpr(sFr), comment="rows after it"))
      if hoistK[0] is not None:
        module.add(SCSelectB32(dst=sgpr(sK), src0=0, src1=hoistK[0], comment="the tile starts past the matrix: skip"))
        hoistK[0] = sgpr(sK)
      module.add(SMinU32(dst=sgpr(sLim), src0=sgpr(sLim), src1=hex(0x7fffffff), comment="for v_min_i32"))
      if spr > 1 and climits[0] != bpe:
        # The chunks of K-tile 1, then of K-tile 0, clamped to the row's last byte (0 when the K-tile has none); the
        # SADDR pair is free until the SADDR below.
        _rowEndBytes(module, pair, bpeShift, sgpr("SizesSum+0"), "K bytes - 1")
        if split:
          module.add(SAddI32(dst=sgpr(pair + 1), src0=sgpr(pair), src1=-rowBytes, comment="- the K-tile 1 offset"))
          module.add(VMed3I32(dst=vgpr(vC1), src0=vgpr(vChunk), src1=0, src2=sgpr(pair + 1), comment="K-tile 1 chunk"))
        module.add(VMed3I32(dst=vgpr(vChunk), src0=vgpr(vChunk), src1=0, src2=sgpr(pair), comment="K-tile 0 chunk"))
        if split and inPlaceK1:
          module.add(VSubU32(dst=vgpr(vC1), src0=vgpr(vC1), src1=vgpr(vChunk), comment="K-tile 1 - K-tile 0 chunk"))
        climits[0] = bpe
      if bpeShift < 0:
        # Two elements a byte: an odd ld starts every other row inside a byte, which the block does not address. (After
        # the chunk limits, which the next tensor may reuse.)
        module.add(SBitcmp1B32(src0=sgpr(ld), src1=0, comment="odd ld%s: skip" % tc))
        module.add(SCBranchSCC1(labelName=endLabel.getLabelName()))
      rows = []
      for p in range(plan["passes"]):
        v0 = newVgpr()
        rowSrc = vgpr(vRow) if spr > 1 else vgpr("Serial")
        if p:
          module.add(VAddU32(dst=vgpr(v0), src0=p * rpp, src1=rowSrc, comment="row of pass %u" % p))
          rowSrc = vgpr(v0)
        module.add(VMinI32(dst=vgpr(v0), src0=sgpr(sLim), src1=rowSrc, comment="row, inside"))
        rows.append(v0)
      # SADDR = A / B + (the batch * its stride + the first row * ld + the first K-tile's K) * bpe, 64-bit.
      ensureBatch()
      module.add(SMulI32(dst=sgpr(pair), src0=batch, src1=sgpr(stride), comment="batch * stride"))
      module.add(SMulHIU32(dst=sgpr(pair + 1), src0=batch, src1=sgpr(stride)))
      module.add(SMulHIU32(dst=sgpr(sLim), src0=sgpr(sFr), src1=sgpr(ld)))
      module.add(SMulI32(dst=sgpr(sFr), src0=sgpr(sFr), src1=sgpr(ld), comment="first row * ld"))
      module.add(SAddU32(dst=sgpr(pair), src0=sgpr(pair), src1=sgpr(sFr)))
      module.add(SAddCU32(dst=sgpr(pair + 1), src0=sgpr(pair + 1), src1=sgpr(sLim)))
      if bpeShift > 0:
        module.add(SLShiftLeftB64(dst=sgpr(pair, 2), shiftHex=bpeShift, src=sgpr(pair, 2), comment="bytes"))
      elif bpeShift < 0:
        module.add(SLShiftRightB64(dst=sgpr(pair, 2), shiftHex=1, src=sgpr(pair, 2), comment="bytes"))
      module.add(SAddU32(dst=sgpr(pair), src0=sgpr(pair), src1=sgpr((address + "+0") % tc), comment="SADDR"))
      module.add(SAddCU32(dst=sgpr(pair + 1), src0=sgpr(pair + 1), src1=sgpr((address + "+1") % tc)))
      addrs0, addrs1 = [], []
      for v0 in rows:
        if split and not inPlaceK1:
          v1 = newVgpr()
          module.add(VMadU32U24(dst=vgpr(v1), src0=vgpr(v0), src1=ldBytes, src2=vgpr(vC1),
                                comment="K-tile 1: row * ld bytes + chunk"))
          addrs1.append(v1)
        if spr > 1:
          module.add(VMadU32U24(dst=vgpr(v0), src0=vgpr(v0), src1=ldBytes, src2=vgpr(vChunk),
                                comment="row * ld bytes + chunk"))
        else:
          module.add(VMulU32U24(dst=vgpr(v0), src0=vgpr(v0), src1=ldBytes, comment="row * ld bytes"))
        addrs0.append(v0)
      if not split or inPlaceK1:
        addrs1 = list(addrs0)
      return {"tc": tc, "pair": pair, "addrs0": addrs0, "addrs1": addrs1, "plan": plan,
              "k1Delta": vC1 if split and inPlaceK1 else None}

    def k0(e):
      for v in e["addrs0"]:
        module.add(GlobalPrefetchB8(vgpr(v), sgpr(e["pair"], 2), gm, "K-tile 0 of %s" % e["tc"]))

    pending = []

    def flush(endLabel):
      """K-tile 1 of the pending K-contiguous tensors for K > DepthU, behind one branch to endLabel (a branch, not an
      EXEC mask: the scheduler moves a prefetch across EXEC writes, never across a branch)."""
      if not pending or tiles != 2:
        pending.clear()
        return False
      module.add(SCmpGtU32(src0=sgpr("SizesSum+0"), src1=du, comment="K > DepthU: K-tile 1"))
      module.add(SCBranchSCC0(labelName=endLabel.getLabelName()))
      for e in pending:
        plan, tc = e["plan"], e["tc"]
        notOwner = _ownerBranch(module, writer, kernel, entry, tc, t[3])
        gm1 = GLOBALModifiers(offset=plan["rowBytes"], scope=CacheScope.SCOPE_SE, th=TemporalHint.TH_NT)
        if e["k1Delta"] is not None:
          for v in e["addrs0"]:
            module.add(VAddU32(dst=vgpr(v), src0=vgpr(e["k1Delta"]), src1=vgpr(v), comment="K-tile 1 chunk"))
        for v in e["addrs1"]:
          module.add(GlobalPrefetchB8(vgpr(v), sgpr(e["pair"], 2), gm1, "K-tile 1 of %s" % tc))
        module.add(notOwner)
      pending.clear()
      return True

    # Lane offsets of 2^31 bytes or more (a SADDR prefetch adds its VGPR offset signed): the rows a K-contiguous
    # tensor's lanes reach, at most 128, keep (rows - 1) * ld24 + chunk below 2^31; with more the guard skips an ld of
    # 2^31 / 2^ceil(log2(rows)) bytes or more.
    ldChecks = []
    for tc in "AB":
      plan = plans[tc]
      if plan["kContig"]:
        rows = plan["passes"] * plan["rowsPerPass"]
        if rows > 128:
          shift = 31 - (rows - 1).bit_length() - int(log2(plan["bpe"]))
          ldChecks.append(("Strides%s+0" % tc, max(shift, 0)))

    setLayout(plans["A"])
    preps = []
    if not hoist:
      # One tensor after the other behind the guard: the tile checks ahead of it.
      for tc, idx in (("A", 0), ("B", 1)):
        mt = plans[tc]["mt"]
        wg = entryWorkGroup(module, kernel, idx, t[1], t[2]) if entry else sgpr("WorkGroup%u" % idx)
        if mt & (mt - 1):
          module.add(SMulI32(dst=sgpr(t[1]), src0=wg, src1=mt, comment="first row of the %s tile" % tc))
        else:
          module.add(SLShiftLeftB32(dst=sgpr(t[1]), shiftHex=mt.bit_length() - 1, src=wg,
                                    comment="first row of the %s tile" % tc))
        module.add(SCmpGeU32(src0=sgpr(t[1]), src1=sgpr("SizesFree+%u" % idx)))
        module.add(SCSelectB32(dst=sgpr(sK), src0=0, src1=sgpr("SizesSum+0") if tc == "A" else sgpr(sK),
                               comment="the tile starts past the matrix: skip"))
    if hoist:
      # Everything but the prefetches ahead of the guard: the guard's SALU hides the VALU latency.
      for (tc, idx), pair in zip((("A", 0), ("B", 1)), pairs):
        preps.append(kPrep(tc, idx, pair, None))
    _guard(module, writer, kernel, where, t[1], t[2], t[3], t[0], done, argTypeRawSgpr, ldChecks, sK)
    # At entry the guard may take t[0], the batch: computed again, ahead of the sections that follow. A section's first
    # branch skips the rest of it, so what the next sections read (the batch, the lane layout, the chunk limits) is
    # computed ahead of it, and a non-hoisted tensor's K-tile 1 goes in its section.
    batchReady[0] = not entry
    if scales or not hoist:
      ensureBatch()
    if hoist:
      for e in preps:
        notOwner = _ownerBranch(module, writer, kernel, entry, e["tc"], t[1])
        k0(e)
        module.add(notOwner)
        pending.append(e)
    else:
      for tc, idx in (("A", 0), ("B", 1)):
        plan = plans[tc]
        endLabel = Label(writer.labels.getNameInc("PGLE_End%s" % tc), "")
        # A skipped section leaves nothing the next one reads: its chunk limits are computed again, and after chunks
        # that the previous section may have clamped in place an M / N-contiguous tensor lays them out again.
        _ownerBranch(module, writer, kernel, entry, tc, t[1], endLabel)
        if climits[0] is not None and not plan["kContig"]:
          layout[0] = None
        climits[0] = None
        if plan["kContig"]:
          e = kPrep(tc, idx, pairs[0], endLabel)
          k0(e)
          pending.append(e)
          flush(endLabel)
          module.add(endLabel)
        else:
          _mContiguous(module, writer, kernel, tc, idx, plan, entry, address, tiles, du, endLabel, vRow, vChunk, vOff,
                       newVgpr, pairs, t, batch, ensureBatch, setLayout, gm)
    if scales:
      k1End = Label(writer.labels.getNameInc("PGLE_EndK1"), "")
      if flush(k1End):
        module.add(k1End)
    else:
      flush(done)
    for tc in scales:
      endLabel = done if tc == scales[-1] else Label(writer.labels.getNameInc("PGLE_End%s" % tc), "")
      _scale(module, writer, kernel, tc, entry, tiles, du, endLabel, vRow, vChunk, vOff, newVgpr, pairs, t, batch,
             ensureBatch, gm, addEnd=endLabel is not done)
      layout[0] = None

  module.add(done)
  if ownVgprs:
    writer.vgprPool.checkIn(vgprBase)
  return module


def _mContiguous(module, writer, kernel, tc, idx, plan, entry, address, tiles, du, endLabel, vRow, vChunk, vOff,
                 newVgpr, pairs, t, batch, ensureBatch, setLayout, gm):
  """An M / N-contiguous tensor: DepthU rows of K from the first K-tile's, MacroTile elements each from the
  work-group's first; lanes clamped with v_med3_i32 to [0, L], L = min(E - T, 2^31 - 1), E the matrix's last byte;
  K-tile 1 moves the SADDR by DepthU rows and clamps again."""
  sP, sLd, sLim, sHi, sRow, sX = pairs[0], t[3], t[1], t[2], pairs[1], pairs[1] + 1
  bpeShift = int(log2(plan["bpe"]))
  mt = plan["mt"]
  ld = "Strides%s+0" % tc
  rows, rowElems = "SizesSum+0", "SizesFree+%u" % idx
  setLayout(plan, True)
  if bpeShift > 0:
    module.add(SLShiftLeftB32(dst=sgpr(sLd), shiftHex=bpeShift, src=sgpr(ld), comment="ld%s bytes" % tc))
    ldBytes = sgpr(sLd)
  elif bpeShift < 0:
    module.add(SBitcmp1B32(src0=sgpr(ld), src1=0, comment="odd ld%s: skip" % tc))
    module.add(SCBranchSCC1(labelName=endLabel.getLabelName()))
    module.add(SLShiftRightB32(dst=sgpr(sLd), shiftHex=1, src=sgpr(ld), comment="ld%s bytes" % tc))
    ldBytes = sgpr(sLd)
  else:
    ldBytes = sgpr(ld)
  if plan["spr"] > 1:
    module.add(VMadU32U24(dst=vgpr(vOff), src0=vgpr(vRow), src1=ldBytes, src2=vgpr(vChunk),
                          comment="row * ld bytes + chunk"))
  else:
    module.add(VMulU32U24(dst=vgpr(vOff), src0=ldBytes, src1=vgpr("Serial"), comment="row * ld bytes"))
  extent(module, sLim, sHi, sP, rows, ldBytes, rowElems, bpeShift)
  wg = entryWorkGroup(module, kernel, idx, sRow, sX) if entry else sgpr("WorkGroup%u" % idx)
  module.add(SMulI32(dst=sgpr(sRow), src0=wg, src1=int(mt * plan["bpe"]), comment="first element of the tile"))
  module.add(SMovB32(dst=sgpr(sX), src=0))
  module.add(SSubU32(dst=sgpr(sLim), src0=sgpr(sLim), src1=sgpr(sRow)))
  # E - T: a T past E skips the tensor. The guard skips a tile past the matrix and a first K-tile past K, but E comes
  # out short for rows of 2^31 bytes or more (extent), and an unclamped lane would then reach past the matrix.
  module.add(SSubBU32(dst=sgpr(sHi), src0=sgpr(sHi), src1=sgpr(sX), comment="E - T"))
  module.add(SCBranchSCC1(labelName=endLabel.getLabelName(), comment="T past E: skip"))
  limit(module, sLim, sHi, "lane offset limit %s" % tc)
  vAddrs = []
  for p in range(plan["passes"]):
    if p == 1:
      rpp = plan["rowsPerPass"]
      if rpp & (rpp - 1):
        module.add(SMulI32(dst=sgpr(sHi), src0=ldBytes, src1=rpp, comment="rows per pass * ld bytes"))
      else:
        module.add(SLShiftLeftB32(dst=sgpr(sHi), shiftHex=rpp.bit_length() - 1, src=ldBytes,
                                  comment="rows per pass * ld bytes"))
    if p:
      module.add(VAddU32(dst=vgpr(vOff), src0=sgpr(sHi), src1=vgpr(vOff), comment="next pass"))
    v = newVgpr()
    module.add(VMed3I32(dst=vgpr(v), src0=vgpr(vOff), src1=0, src2=sgpr(sLim), comment="clamp"))
    vAddrs.append(v)
  ensureBatch()
  bstride = "Strides%s+1" % tc
  module.add(SMulI32(dst=sgpr(sP), src0=batch, src1=sgpr(bstride), comment="batch offset"))
  module.add(SMulHIU32(dst=sgpr(sP + 1), src0=batch, src1=sgpr(bstride)))
  if bpeShift > 0:
    module.add(SLShiftLeftB64(dst=sgpr(sP, 2), shiftHex=bpeShift, src=sgpr(sP, 2)))
  elif bpeShift < 0:
    module.add(SLShiftRightB64(dst=sgpr(sP, 2), shiftHex=1, src=sgpr(sP, 2), comment="batch bytes"))
  module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr((address + "+0") % tc), comment="SADDR"))
  module.add(SAddCU32(dst=sgpr(sP + 1), src0=sgpr(sP + 1), src1=sgpr((address + "+1") % tc)))
  module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sRow), comment="+ T"))
  module.add(SAddCU32(dst=sgpr(sP + 1), src0=sgpr(sP + 1), src1=sgpr(sX)))
  saddr = sgpr(sP, 2)
  for v in vAddrs:
    module.add(GlobalPrefetchB8(vgpr(v), saddr, gm, "K-tile 0 of %s" % tc))
  if tiles == 2:
    module.add(SCmpGtU32(src0=sgpr("SizesSum+0"), src1=du, comment="K > DepthU: K-tile 1"))
    module.add(SCBranchSCC0(labelName=endLabel.getLabelName()))
    # DepthU rows further: the SADDR moves by DepthU * ld bytes and the limit shrinks by as much.
    module.add(SMulHIU32(dst=sgpr(sHi), src0=ldBytes, src1=du))
    module.add(SMulI32(dst=sgpr(sX), src0=ldBytes, src1=du, comment="DepthU * ld bytes"))
    module.add(SCmpLgU32(src0=sgpr(sHi), src1=0))
    module.add(SCBranchSCC1(labelName=endLabel.getLabelName(), comment="K-tile 1 past 4 GiB"))
    module.add(SSubU32(dst=sgpr(sLim), src0=sgpr(sLim), src1=sgpr(sX), comment="lane offset limit"))
    module.add(SCBranchSCC1(labelName=endLabel.getLabelName(), comment="K-tile 1 past the limit"))
    module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sX), comment="SADDR + DepthU rows"))
    module.add(SAddCU32(dst=sgpr(sP + 1), src0=sgpr(sP + 1), src1=0))
    for v in vAddrs:
      module.add(VMed3I32(dst=vgpr(v), src0=vgpr(v), src1=0, src2=sgpr(sLim), comment="clamp"))
    for v in vAddrs:
      module.add(GlobalPrefetchB8(vgpr(v), saddr, gm, "K-tile 1 of %s" % tc))
  module.add(endLabel)


def _scale(module, writer, kernel, tc, entry, tiles, du, endLabel, vRow, vChunk, vOff, newVgpr, pairs, t, batch,
           ensureBatch, gm, addEnd):
  """An MX scale tensor: per K group of the K-tile one range of the tile's scale rows; lane = (group, line of the
  range), clamped to E = ceil(K / MatrixInstK) * pitch - 1 of the batch's scales."""
  lineBytes = writer.states.regCaps["GlobalPrefetchSize"]
  sP, sLd, sLim, sHi, sRow, sX = pairs[0], t[3], t[1], t[2], pairs[1], pairs[1] + 1
  sp = _scalePlan(kernel, tc, lineBytes)
  idx = 0 if tc == "MXSA" else 1
  mxUnit, mxTile, gpt, cpg, rangeBytes = sp["mxUnit"], sp["mxTile"], sp["gpt"], sp["cpg"], sp["rangeBytes"]
  mik = kernel["MatrixInstK"]
  size = "SizesFree+%u" % idx
  vAddr = newVgpr()
  module.add(VLShiftRightB32(dst=vgpr(vRow), shiftHex=int(log2(cpg)), src=vgpr("Serial"), comment="K group of the lane"))
  module.add(VMed3I32(dst=vgpr(vRow), src0=0, src1=gpt - 1, src2=vgpr(vRow), comment="groups of the K-tile"))
  module.add(VAndB32(dst=vgpr(vChunk), src0=cpg - 1, src1=vgpr("Serial"), comment="line of the group's range"))
  module.add(VLShiftLeftB32(dst=vgpr(vChunk), shiftHex=int(log2(lineBytes)), src=vgpr(vChunk)))
  module.add(VMed3I32(dst=vgpr(vChunk), src0=0, src1=rangeBytes - 1, src2=vgpr(vChunk),
                      comment="inside the range (the last lane: its end)"))
  # Pitch of a K group: ceil(Size / MXBlockFree) scale rows of mxUnit bytes.
  if mxTile > 1:
    module.add(SAddU32(dst=sgpr(sLd), src0=sgpr(size), src1=mxTile - 1))
    module.add(SLShiftRightB32(dst=sgpr(sLd), shiftHex=int(log2(mxTile)), src=sgpr(sLd), comment="scale rows"))
    module.add(SMulI32(dst=sgpr(sLd), src0=sgpr(sLd), src1=mxUnit, comment="%s K group pitch" % tc))
  else:
    module.add(SMulI32(dst=sgpr(sLd), src0=sgpr(size), src1=mxUnit, comment="%s K group pitch" % tc))
  module.add(VMadU32U24(dst=vgpr(vOff), src0=vgpr(vRow), src1=sgpr(sLd), src2=vgpr(vChunk),
                        comment="group * pitch + line"))
  # E = ceil(K / MatrixInstK) * pitch - 1, 64-bit.
  module.add(SAddU32(dst=sgpr(sLim), src0=sgpr("SizesSum+0"), src1=mik - 1))
  module.add(SLShiftRightB32(dst=sgpr(sLim), shiftHex=int(log2(mik)), src=sgpr(sLim), comment="K groups"))
  module.add(SMulHIU32(dst=sgpr(sHi), src0=sgpr(sLim), src1=sgpr(sLd)))
  module.add(SMulI32(dst=sgpr(sLim), src0=sgpr(sLim), src1=sgpr(sLd)))
  module.add(SSubU32(dst=sgpr(sLim), src0=sgpr(sLim), src1=1))
  module.add(SSubBU32(dst=sgpr(sHi), src0=sgpr(sHi), src1=0, comment="E, 64-bit"))
  # T = the first K-tile's first group * pitch + the tile's first scale row * mxUnit, 64-bit.
  wg = entryWorkGroup(module, kernel, idx, sRow, sX) if entry else sgpr("WorkGroup%u" % idx)
  module.add(SMulI32(dst=sgpr(sRow), src0=wg, src1=sp["mt"], comment="first row of the tile"))
  if mxTile > 1:
    module.add(SLShiftRightB32(dst=sgpr(sRow), shiftHex=int(log2(mxTile)), src=sgpr(sRow), comment="scale row"))
  module.add(SMulI32(dst=sgpr(sRow), src0=sgpr(sRow), src1=mxUnit, comment="* mxUnit"))
  module.add(SMovB32(dst=sgpr(sX), src=0))
  module.add(SSubU32(dst=sgpr(sLim), src0=sgpr(sLim), src1=sgpr(sRow)))
  # E - T: a T past E skips the scales (the guard skips a tile past the matrix and a first K-tile past K; this keeps an
  # unclamped lane from reaching past the scales should T still pass E).
  module.add(SSubBU32(dst=sgpr(sHi), src0=sgpr(sHi), src1=sgpr(sX), comment="E - T"))
  module.add(SCBranchSCC1(labelName=endLabel.getLabelName(), comment="T past E: skip"))
  limit(module, sLim, sHi, "lane offset limit %s" % tc)
  module.add(VMed3I32(dst=vgpr(vAddr), src0=vgpr(vOff), src1=0, src2=sgpr(sLim), comment="clamp"))
  # SADDR = the scales of the batch + T, 64-bit (one-byte scales: the batch stride is in bytes).
  ensureBatch()
  module.add(SMulI32(dst=sgpr(sP), src0=batch, src1=sgpr("Strides%s+1" % tc), comment="batch offset"))
  module.add(SMulHIU32(dst=sgpr(sP + 1), src0=batch, src1=sgpr("Strides%s+1" % tc)))
  module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr("Address%s+0" % tc), comment="SADDR"))
  module.add(SAddCU32(dst=sgpr(sP + 1), src0=sgpr(sP + 1), src1=sgpr("Address%s+1" % tc)))
  module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sRow), comment="+ T"))
  module.add(SAddCU32(dst=sgpr(sP + 1), src0=sgpr(sP + 1), src1=sgpr(sX)))
  module.add(GlobalPrefetchB8(vgpr(vAddr), sgpr(sP, 2), gm, "K-tile 0 of %s" % tc))
  if tiles == 2:
    module.add(SCmpGtU32(src0=sgpr("SizesSum+0"), src1=du, comment="K > DepthU: K-tile 1"))
    module.add(SCBranchSCC0(labelName=endLabel.getLabelName()))
    # gpt K groups further: the SADDR moves by gpt * pitch and the limit shrinks by as much.
    module.add(SMulI32(dst=sgpr(sX), src0=sgpr(sLd), src1=gpt, comment="K-tile of %s" % tc))
    module.add(SSubU32(dst=sgpr(sLim), src0=sgpr(sLim), src1=sgpr(sX), comment="lane offset limit"))
    module.add(SCBranchSCC1(labelName=endLabel.getLabelName(), comment="K-tile 1 past the limit"))
    module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sX), comment="SADDR + a K-tile"))
    module.add(SAddCU32(dst=sgpr(sP + 1), src0=sgpr(sP + 1), src1=0))
    module.add(VMed3I32(dst=vgpr(vAddr), src0=vgpr(vAddr), src1=0, src2=sgpr(sLim), comment="clamp"))
    module.add(GlobalPrefetchB8(vgpr(vAddr), sgpr(sP, 2), gm, "K-tile 1 of %s" % tc))
  if addEnd:
    module.add(endLabel)
