# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for PrefetchGL2Entry (Components/GL2EntryPrefetch.py): the placement, the lane layout of K- and
M / N-contiguous tensors (F4 included) and of MX scales, the 64-bit extent and the lane offset limit, the reject
reasons, the auto mode (its rule, the resolution of the input -1 and its runtime checks) and the emitted block at entry
and after the tile setup, with batches, a runtime GSU, a device scalar alpha, grouped GEMMs, the subtile body, the four
transposes and MXF4; the emitted block run on problems (addresses inside the matrices, rows
prefetched, guards). CPU only."""

import re
from types import SimpleNamespace

import pytest
from rocisa.code import Module

from tensilelite.Common.DataType import DataType
from tensilelite.Components import GL2EntryPrefetch
from tensilelite.Components.GL2EntryPrefetch import AFTER_NOOP, AFTER_TILE, ENTRY

from emit_test_helpers import emit_asm

pytestmark = pytest.mark.unit

LINE = 256
M32 = (1 << 32) - 1


def _kernel(**overrides):
  """The keys placement() reads, for a non-persistent cluster kernel without a cluster remap."""
  kernel = {"PrefetchGL2Entry": 1, "ClusterDim": [2, 1], "ClusterAIDMapping": -1,
            "TileProcessingStrategy": "None", "SpaceFillingAlgo": [],
            "ProblemType": {"FusedA2A": "Disabled", "GroupedGemm": False}}
  kernel.update(overrides)
  return kernel


@pytest.mark.parametrize("overrides, noop, entryAllowed, expected", [
  ({}, False, True, ENTRY),
  ({}, True, False, AFTER_NOOP),
  ({}, False, False, AFTER_TILE),
  ({"ClusterAIDMapping": -2}, False, True, AFTER_TILE),
  ({"SpaceFillingAlgo": [1]}, False, True, AFTER_TILE),
  ({"ProblemType": {"FusedA2A": "Disabled", "GroupedGemm": True}}, True, True, AFTER_TILE),
  ({"PrefetchGL2Entry": 0}, False, True, None),
])
def test_placement(overrides, noop, entryAllowed, expected):
  """ENTRY only where the work-group ids are final after the cluster_id s_getreg (no cluster remap, no space-filling
  order) and the block may go there; a TDMStoreInst kernel then takes it after its LDS no-op atomic, every other kernel
  after the tile setup, a grouped GEMM after it has found its GEMM."""
  assert GL2EntryPrefetch.placement(_kernel(**overrides), noop, entryAllowed) == expected


_TN, _NN = ([3, 0, 2], [3, 1, 2]), ([0, 3, 2], [3, 1, 2])


def _planKernel(du, bpe=2, numThreads=128, mt=(256, 256), ia=_TN):
  dt = {0.5: DataType("F4"), 1: DataType("f8"), 2: DataType("b"), 4: DataType("s"), 8: DataType("d")}[bpe]
  return {"DepthU": du, "NumThreads": numThreads, "MacroTile0": mt[0], "MacroTile1": mt[1],
          "ProblemType": {"DataTypeA": dt, "DataTypeB": dt, "IndexAssignmentsA": ia[0], "IndexAssignmentsB": ia[1]}}


@pytest.mark.parametrize("du, spr, chunk", [(32, 1, 64), (96, 1, 192), (128, 1, 256), (192, 2, 256),
                                            (256, 2, 256), (384, 4, 256), (640, 8, 256), (1024, 8, 256)])
def test_lanes_cover_the_whole_k_tile_row(du, spr, chunk):
  """A power of two of lanes per bf16 row, enough to cover DepthU * 2 bytes with chunks of the prefetch size,
  also for a DepthU that is not a power of two."""
  plan = GL2EntryPrefetch._tensorPlan(_planKernel(du), "A", LINE)
  assert (plan["spr"], plan["chunk"]) == (spr, chunk)
  assert plan["spr"] * plan["chunk"] >= du * 2
  assert plan["rowsPerPass"] == 128 // spr


def test_passes_are_capped():
  """At most MAX_PASSES prefetch instructions per tensor and K-tile."""
  plan = GL2EntryPrefetch._tensorPlan(_planKernel(1024, numThreads=64, mt=(512, 16)), "A", LINE)
  assert plan["passes"] == GL2EntryPrefetch.MAX_PASSES


@pytest.mark.parametrize("mt0, du, spr, chunk, passes", [(256, 64, 2, 256, 1), (64, 128, 1, 128, 1),
                                                          (512, 256, 4, 256, 8), (96, 32, 1, 192, 1)])
def test_m_contiguous_rows_are_k(mt0, du, spr, chunk, passes):
  """A of Ailk: a row is MacroTile0 elements of one K, the tile DepthU rows; B of Bljk keeps rows of K."""
  kernel = _planKernel(du, numThreads=128, mt=(mt0, 128), ia=_NN)
  plan = GL2EntryPrefetch._tensorPlan(kernel, "A", LINE)
  assert not plan["kContig"] and plan["rowBytes"] == mt0 * 2 and plan["tileRows"] == du
  assert (plan["spr"], plan["chunk"], plan["passes"]) == (spr, chunk, passes)
  assert plan["spr"] * plan["chunk"] >= mt0 * 2
  assert GL2EntryPrefetch._tensorPlan(kernel, "B", LINE)["kContig"]


@pytest.mark.parametrize("mt, du, bpe, pgr, tiles", [
  ((128, 128), 128, 2, 2, 2), ((64, 256), 256, 2, 2, 2), ((128, 224), 128, 2, 2, 2),  # both bounds
  ((256, 128), 128, 2, 2, 1),   # 2^22, but MacroTile0 256 (the work alone takes it: 1.2 to 5.2 % slower)
  ((128, 160), 256, 2, 2, 1),   # MacroTile0 128, but past 2^22 (MacroTile0 alone takes it: 2.5 % slower)
  ((256, 256), 128, 2, 2, 1),
  ((128, 128), 64, 2, 2, 1), ((64, 64), 256, 0.5, 2, 1),   # a row of DepthU shorter than a line
  ((128, 128), 128, 2, 1, 1),                              # PrefetchGlobalRead 1
])
def test_second_k_tile_for_narrow_small_k_tiles_of_a_line(mt, du, bpe, pgr, tiles):
  """numTiles, when the kernel is generated: the second K-tile for PrefetchGlobalRead >= 2, a MacroTile0 of at most
  SECOND_KTILE_MAX_MT0 (128), a K-tile of at most SECOND_KTILE_MAX_WORK (2^22 = MacroTile0 * MacroTile1 * DepthU) and a
  DepthU of at least a line of A and of B (BF16: 128), else only the first."""
  kernel = dict(_planKernel(du, bpe=bpe, mt=mt), PrefetchGlobalRead=pgr)
  assert GL2EntryPrefetch.SECOND_KTILE_MAX_MT0 == 128 and GL2EntryPrefetch.SECOND_KTILE_MAX_WORK == 1 << 22
  assert GL2EntryPrefetch.numTiles(kernel, LINE) == tiles


@pytest.mark.parametrize("du, ia, mt0, rowBytes, spr, chunk", [
  (256, _TN, 256, 128, 1, 128), (512, _TN, 256, 256, 1, 256), (1024, _TN, 256, 512, 2, 256),
  (256, _NN, 256, 128, 1, 128), (128, _NN, 1024, 512, 2, 256)])
def test_f4_rows_are_two_elements_a_byte(du, ia, mt0, rowBytes, spr, chunk):
  """F4 holds two elements a byte: a K-tile row of DepthU (K-contiguous) or MacroTile (M-contiguous) elements is half
  as many bytes."""
  plan = GL2EntryPrefetch._tensorPlan(_planKernel(du, bpe=0.5, mt=(mt0, 256), ia=ia), "A", LINE)
  assert plan["bpe"] == 0.5 and (plan["rowBytes"], plan["spr"], plan["chunk"]) == (rowBytes, spr, chunk)


def _mxKernel(du=256, free=1, mt=(128, 448), numThreads=256, mik=128, block=32):
  """An MXF4 kernel: E8 scales of MXBlock K elements, MatrixInstK / MXBlock of them a scale row of a K group."""
  e8, f4 = DataType("E8"), DataType("F4")
  return {"DepthU": du, "MatrixInstK": mik, "NumThreads": numThreads, "MacroTile0": mt[0], "MacroTile1": mt[1],
          "MXScaleFormat": "InMemorySwizzle",
          "ProblemType": {"DataTypeA": f4, "DataTypeB": f4, "DataTypeMXSA": e8, "DataTypeMXSB": e8,
                          "MXBlockA": block, "MXBlockB": block, "MXBlockFreeA": free, "MXBlockFreeB": free,
                          "IndexAssignmentsA": _TN[0], "IndexAssignmentsB": _TN[1]}}


@pytest.mark.parametrize("mt, free, du, rows, rangeBytes, gpt, cpg", [
  (128, 1, 256, 128, 512, 2, 4), (448, 1, 256, 448, 1792, 2, 8), (16, 1, 512, 16, 64, 4, 2),
  (224, 128, 256, 3, 12, 2, 2), (256, 128, 256, 2, 8, 2, 2), (64, 128, 256, 1, 4, 2, 2)])
def test_scale_k_tile_is_one_range_per_k_group(mt, free, du, rows, rangeBytes, gpt, cpg):
  """Per K group of MatrixInstK (128) the tile's scale rows of mxUnit (128 / 32 = 4) bytes are one range: MacroTile
  rows, or with an MXBlockFree of 128 the rows a tile can intersect from any start phase. A power of two of lanes
  per group covers the range from any start inside a line: lanes at line steps and one at the range's end."""
  sp = GL2EntryPrefetch._scalePlan(_mxKernel(du=du, free=free, mt=(mt, mt)), "MXSA", LINE)
  assert sp["mxUnit"] == 4 and (sp["rows"], sp["rangeBytes"], sp["gpt"], sp["cpg"]) == (rows, rangeBytes, gpt, cpg)
  assert (sp["cpg"] - 1) * LINE >= sp["rangeBytes"] and sp["lanes"] == gpt * cpg
  assert GL2EntryPrefetch.scaleTensors(_mxKernel()) == ["MXSA", "MXSB"]
  assert GL2EntryPrefetch.numVgprs(_mxKernel(), LINE) == 3 + 1 + 2 + 2


@pytest.mark.parametrize("overrides, reason", [
  ({}, None),
  ({"MXScaleFormat": "NoSwizzle"}, "InMemorySwizzle only"),
  ({"MatrixInstK": 96}, "MatrixInstK"),
  ({"DepthU": 64}, "MatrixInstK"),
  ({"MXBlockA": 48}, "MatrixInstK"),
  ({"MXBlockFreeB": 96}, "power-of-two MXBlockFree"),
  ({"DataTypeMXSB": DataType("h")}, "one-byte MX scales"),
  ({"NumThreads": 8}, "too many scale lines"),
])
def test_scale_reject_reason(overrides, reason):
  """The block addresses the swizzled scales of the tensor loads, K groups of a power-of-two MatrixInstK that holds
  whole MXBlocks and divides DepthU, scale rows of a power-of-two MXBlockFree, one lane per line of a K-tile."""
  kernel = _mxKernel()
  for key, value in overrides.items():
    (kernel["ProblemType"] if key in kernel["ProblemType"] else kernel)[key] = value
  got = [GL2EntryPrefetch._scaleRejectReason(kernel, tc, LINE) for tc in ("MXSA", "MXSB")]
  got = next((r for r in got if r), None)
  assert got is None if reason is None else reason in got


class _Salu:
  """The SALU of extent and limit on named and numbered sgprs (scc: carry, borrow or compare)."""

  def __init__(self, regs):
    self.s, self.scc = dict(regs), 0

  def val(self, op):
    if op in self.s:
      return self.s[op]
    return int(op, 0) & M32

  def run(self, module):
    signed = lambda x: x - (1 << 32) if x & 0x80000000 else x
    for line in str(module).splitlines():
      code = line.split("//")[0].strip()
      if not code or code.endswith(":"):
        continue
      mnemonic, _, rest = code.partition(" ")
      ops = [o.strip() for o in rest.split(",")]
      a = [self.val(o) for o in ops[1:]]
      if mnemonic == "s_cmp_lg_u32":
        self.scc = int(self.val(ops[0]) != self.val(ops[1]))
        continue
      if mnemonic in ("s_add_u32", "s_addc_u32"):
        r = a[0] + a[1] + (self.scc if mnemonic == "s_addc_u32" else 0)
        self.scc = int(r > M32)
        self.s[ops[0]] = r & M32
        continue
      if mnemonic in ("s_sub_u32", "s_subb_u32"):
        r = a[0] - a[1] - (self.scc if mnemonic == "s_subb_u32" else 0)
        self.scc = int(r < 0)
        self.s[ops[0]] = r & M32
        continue
      if mnemonic == "s_mov_b32":
        r = a[0]
      elif mnemonic == "s_add_i32":
        r = signed(a[0]) + signed(a[1])
      elif mnemonic == "s_mul_i32":
        r = a[0] * a[1]
      elif mnemonic == "s_mul_hi_u32":
        r = (a[0] * a[1]) >> 32
      elif mnemonic == "s_cselect_b32":
        r = a[0] if self.scc else a[1]
      elif mnemonic == "s_min_u32":
        r = min(a)
      elif mnemonic == "s_max_i32":
        r = max(signed(a[0]), signed(a[1]))
      elif mnemonic == "s_lshr_b32":
        r = a[0] >> (a[1] & 31)
      else:
        m = re.match(r"s_lshl(\d)_add_u32$", mnemonic)
        assert m, code
        r = (a[0] << int(m.group(1))) + a[1]
      self.s[ops[0]] = r & M32
    return self.s


@pytest.mark.parametrize("rows, ld, k, bpeShift", [
  (1, 4096, 4096, 1), (8192, 4096, 4096, 1), (300, 1 << 20, 1000, 1),
  (1 << 16, 1 << 16, 8192, 1),                 # (rows - 1) * ld bytes just below 2^32
  (573776, 6512 * 2, 6512, 1),                 # 7.5 GB of A: (rows - 1) * ld above 2^32
  (40000, 30000, 30000, 1),                    # 2^31 <= (rows - 1) * ld < 2^32
  (1, 100, 100, 1), (1, 64, 64, 0),            # one row
  (2, 3, 3, 3), (7, 1 << 30, 16, 0),
  (922208, 2240 * 2, 2240, 1),                 # an M-contiguous A: K rows of M elements
  (8192, 4096, 4095, -1),                      # F4: ceil(K / 2) bytes of an odd K
  (573776, 6512, 6511, -1), (300, 1 << 21, 999, -1), (1, 64, 1, -1),
  (2, 1100000000, 1100000000, 1),              # rows of 2.2 GB: E without the row bytes (short)
])
def test_extent_and_limit_are_64_bit(rows, ld, k, bpeShift):
  """E = (rows - 1) * ld + max(row bytes - 1, 0) bytes is exact in 64 bits (F4: ld / 2 and ceil(K / 2) bytes) for rows
  below 2^31 bytes, short by the row bytes for longer ones (the max is signed), and the lane offset limit min(E - T,
  2^31 - 1) is positive for v_med3_i32 also when the tile starts past 2 GiB or 4 GiB."""
  module = Module("extent")
  rowBytes = ((ld << bpeShift) if bpeShift >= 0 else ld >> 1) & M32
  regs = {"s[sgprSizesFree+0]": rows, "s[sgprSizesSum+0]": k, "s12": rowBytes}
  GL2EntryPrefetch.extent(module, 10, 11, 13, "SizesFree+0", "s12", "SizesSum+0", bpeShift)
  s = _Salu(regs).run(module)
  kBytes = (k << bpeShift) if bpeShift >= 0 else (k + 1) >> 1
  e = (rows - 1) * rowBytes + (kBytes - 1 if kBytes - 1 < 1 << 31 else 0)
  assert s["s10"] + (s["s11"] << 32) == e
  for t in {0, max(e - 100, 0), max(e - (1 << 31) - 5, 0), e}:
    d = e - t
    module = Module("limit")
    GL2EntryPrefetch.limit(module, 10, 11, "limit")
    lim = _Salu({"s10": d & M32, "s11": d >> 32}).run(module)["s10"]
    assert lim == min(d, (1 << 31) - 1) and lim < (1 << 31)



def _rejectState(isa=(12, 5, 0), **overrides):
  bf16 = DataType("b")
  pt = {"IndexAssignmentsA": [3, 0, 2], "IndexAssignmentsB": [3, 1, 2], "UseInitialStridesAB": False,
        "SwizzleTensorA": False, "SwizzleTensorB": False, "Sparse": 0, "DataTypeA": bf16, "DataTypeB": bf16,
        "Batched": True, "StridedBatched": True, "GroupedGemm": False, "SupportUserArgs": True,
        "ComputeDataType": DataType("s"), "FusedA2A": "Disabled"}
  state = {"enableTDMA": True, "enableTDMB": True, "DepthU": 64, "NumThreads": 128, "MacroTile0": 256,
           "MacroTile1": 256, "ProblemType": pt, "ClusterDim": [2, 1], "TileProcessingStrategy": "None",
           "GlobalSplitU": 1}
  for key, value in overrides.items():
    (pt if key in pt else state)[key] = value
  return isa, state


@pytest.mark.parametrize("isa, overrides, reason", [
  ((12, 5, 0), {}, None),
  ((12, 5, 1), {}, "requires gfx1250"),
  ((9, 5, 0), {}, "requires gfx1250"),
  ((12, 5, 0), {"enableTDMB": False}, "tensor loads of A and B"),
  # no benefit now: clusterless and persistent kernels, a compile-time GSU > 1
  ((12, 5, 0), {"ClusterDim": [1, 1]}, "requires clusters"),
  ((12, 5, 0), {"ClusterDim": [1, 2]}, None),
  ((12, 5, 0), {"TileProcessingStrategy": "DataParallel"}, "persistent"),
  ((12, 5, 0), {"TileProcessingStrategy": "StreamK"}, "persistent"),
  ((12, 5, 0), {"GlobalSplitU": 2}, "GlobalSplitU > 1"),
  ((12, 5, 0), {"GlobalSplitU": -1}, None),
  ((12, 5, 0), {"GlobalSplitU": 0}, None),
  ((12, 5, 0), {"IndexAssignmentsA": [0, 3, 2]}, None),
  ((12, 5, 0), {"IndexAssignmentsB": [1, 3, 2]}, None),
  ((12, 5, 0), {"IndexAssignmentsA": [0, 3, 2], "IndexAssignmentsB": [1, 3, 2]}, None),
  ((12, 5, 0), {"IndexAssignmentsA": [3, 2, 0]}, "Alik / Ailk"),
  ((12, 5, 0), {"StridedBatched": False}, "pointer arrays"),
  ((12, 5, 0), {"DepthU": 32768}, "one pass"),
  ((12, 5, 0), {"GroupedGemm": True}, None),
  ((12, 5, 0), {"Sparse": 1}, "Sparse"),
  ((12, 5, 0), {"SwizzleTensorA": True}, "unswizzled"),
  ((12, 5, 0), {"UseInitialStridesAB": True}, "unswizzled"),
  ((12, 5, 0), {"SupportUserArgs": False}, "SupportUserArgs"),
  ((12, 5, 0), {"FusedA2A": "A2AGemm"}, "A2AGemm"),
  ((12, 5, 0), {"ComputeDataType": DataType("c")}, "alpha == 0 guard"),
  ((12, 5, 0), {"DataTypeA": DataType("F4"), "DataTypeB": DataType("F4"), "DepthU": 256}, None),
  ((12, 5, 0), {"DataTypeA": DataType("F6"), "DataTypeB": DataType("F6"), "DepthU": 256}, "1/2, 1, 2, 4 or 8 bytes"),
])
def test_reject_reason(isa, overrides, reason):
  isa, state = _rejectState(isa, **overrides)
  got = GL2EntryPrefetch.rejectReason(state, isa, LINE)
  assert got is None if reason is None else reason in got


@pytest.mark.parametrize("isa, overrides, on", [
  ((12, 5, 0), {}, True),
  ((12, 5, 0), {"ClusterDim": [1, 2]}, True),
  ((12, 5, 0), {"ClusterDim": [1, 1]}, False),
  ((12, 5, 0), {"TileProcessingStrategy": "DataParallel"}, False),
  ((12, 5, 0), {"TileProcessingStrategy": "StreamK"}, False),
  ((12, 5, 0), {"GlobalSplitU": 64}, False),
  ((12, 5, 0), {"enableTDMB": False}, False),
  ((12, 5, 1), {}, False),
])
def test_auto_rule(isa, overrides, on):
  """PrefetchGL2Entry=-1 takes a kernel of a measured type that supports the block (rejectReason: clusters of more than
  one work-group, not persistent, no compile-time GSU > 1, ...); any other kernel is off, not rejected."""
  isa, state = _rejectState(isa, **overrides)
  assert GL2EntryPrefetch.autoRule(state, isa, LINE) == on


@pytest.mark.parametrize("a, b, mx, kind", [
  ("b", "b", 0, "bf16"), ("F4", "F4", 32, "mxf4"),
  ("h", "h", 0, None), ("f8", "f8", 0, None), ("f8", "f8", 32, None), ("b8", "f8", 0, None), ("s", "s", 0, None),
  ("i8", "i8", 0, None), ("F4", "F4", 0, None), ("b", "h", 0, None),
])
@pytest.mark.parametrize("ia", [_TN, _NN])
def test_auto_takes_the_measured_types_only(a, b, mx, kind, ia):
  """autoKind names the problem types measured on gfx1250, TN: BF16 A and B without MX scales ("bf16"), F4 A and B with
  them ("mxf4"); any other type or transpose is None. Auto mode is on for the kinds of AUTO_KINDS only (BF16), off (the
  kernel of 0) for the others, which are on only when set to 1."""
  kind = kind if ia == _TN else None
  _, state = _rejectState(DataTypeA=DataType(a), DataTypeB=DataType(b), ClusterDim=[2, 1], TileProcessingStrategy="None",
                          IndexAssignmentsA=list(ia[0]), IndexAssignmentsB=list(ia[1]))
  state["ProblemType"].update(MXBlockA=mx, MXBlockB=mx)
  assert GL2EntryPrefetch.autoKind(state) == kind
  assert GL2EntryPrefetch.autoRule(state, (12, 5, 0), LINE) == (kind == "bf16")


# --- emitted kernels -------------------------------------------------------------------------------------------

def _params(gfx1250_iim, mi=None, **overrides):
  """A bf16 TN gfx1250 kernel with tensor loads of A and B, PrefetchGL2Entry=1, PGR2, DepthU 64."""
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

  isa = gfxToIsa("gfx1250")
  mi = mi or [16, 16, 32, 1, 1, 4, 4, 2, 2]
  problemType = {
    "OperationType": "GEMM", "DataType": "B", "MacDataTypeA": "B", "MacDataTypeB": "B",
    "DestDataType": "B", "ComputeDataType": "s", "HighPrecisionAccumulate": True,
    "TransposeA": True, "TransposeB": False, "UseBeta": True, "Batched": True,
    "MXBlockA": 0, "MXBlockB": 0,
  }
  problemType.update(overrides.pop("ProblemType", {}))
  params = {
    "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
    "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 64,
    "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
    "ScheduleIterAlg": 4, "StaggerU": 32, "GlobalSplitU": 1, "InnerUnroll": 1,
    "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
    "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0,
    "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
    "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1,
    "LocalReadVectorWidth": -1, "SourceSwap": False, "ExpandPointerSwap": False,
    "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3, "LDSTrInst": False,
    "StreamK": 0, "StreamKForceDPOnly": 0, "PrefetchAcrossPersistent": 0,
    "UseSubtileImpl": False, "StoreRemapVectorWidth": 0,
    "DirectToVgprA": False, "DirectToVgprB": False,
    "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1,
    "TDMFuse": 0, "TDMSplit": False, "InitCIterWmma": 0, "PrefetchGL2Entry": 1,
  }
  params.update(overrides)
  if "TileProcessingStrategy" in overrides:
    del params["StreamK"], params["StreamKForceDPOnly"]
  params.update(matrixInstructionToMIParameters(
    mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"], gfx1250_iim))
  return params


def _emit(gfx1250_iim, assembler, mi=None, **overrides):
  sol, asm = emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, mi, **overrides))
  assert asm, "rejected: %s" % sol.get("RejectReason", "?")
  return [line.split("//")[0].strip() for line in asm.splitlines()], asm


def _first(lines, pattern, start=0):
  return next(i for i in range(start, len(lines)) if re.search(pattern, lines[i]))


def _last(lines, pattern, end):
  return next(i for i in range(end - 1, -1, -1) if re.search(pattern, lines[i]))


# The instructions the block goes after, taken to wait for XCNT == 0, that is for every prefetch translation.
_XCNT_WAIT = re.compile(r"^(s_getreg|s_setreg|s_load|s_buffer_load|s_sendmsg_rtn|ds_)")


def _prefetches(asm, tc="A", tile=0):
  return [i for i, line in enumerate(asm.splitlines()) if re.search(r"_prefetch_b8 .*// K-tile %u of %s" % (tile, tc), line)]


_SCC_WRITE = re.compile(r"^s_(cmp|and|or|xor|add|sub|lshl|lshr|ashr|bfe|bitcmp|min|max|not|abs)")


def _pathToFirstTensorLoad(lines, start):
  """The lines from start to the first tensor load on the path of ArgType 0: branches on a compare of the ArgType
  byte follow it, s_branch jumps, other conditional branches fall through."""
  labels = {line[:-1]: i for i, line in enumerate(lines) if re.match(r"^\w+:$", line)}
  argType, scc, path, i = set(), None, [], start
  while not lines[i].startswith("tensor_load_to_lds "):
    assert len(path) < len(lines)
    line, nxt = lines[i], i + 1
    path.append(line)
    ops = [o.strip() for o in line.partition(" ")[2].split(",")]
    jump = re.match(r"^s_(branch|cbranch_scc[01]) (\w+)$", line)
    if re.match(r"^s_and_b32 s\S+, s\[sgprArgType\], 0xff$", line):
      argType.add(ops[0])
      scc = None
    elif re.match(r"^s_cmp_(eq|lg)_u32 ", line) and ops[0] in argType and re.match(r"^-?\d+$", ops[1]):
      scc = (int(ops[1]) == 0) == line.startswith("s_cmp_eq")
    elif jump and jump.group(1) == "branch":
      nxt = labels[jump.group(2)]
    elif jump:
      if scc is not None and scc == (jump.group(1) == "cbranch_scc1"):
        nxt = labels[jump.group(2)]
    elif _SCC_WRITE.match(line):
      scc = None
    i = nxt
  return path


def _assertBlockAheadOfFirstTensorLoad(lines, asm):
  """Every prefetch of K-tile 0 precedes the first tensor load, and nothing on the way waits for XCNT."""
  pf = _prefetches(asm, "A") + _prefetches(asm, "B")
  assert pf
  assert max(pf) < _first(lines, r"^tensor_load_to_lds ")
  assert not [line for line in _pathToFirstTensorLoad(lines, min(pf)) if _XCNT_WAIT.match(line)]


def test_off_emits_nothing(gfx1250_iim, assembler):
  """PrefetchGL2Entry=0 emits no block and leaves the name alone; on, the name carries PGLE1."""
  lines, asm = _emit(gfx1250_iim, assembler, PrefetchGL2Entry=0)
  assert not _prefetches(asm) and "PrefetchGL2Entry" not in asm
  assert "PGLE" not in _first_name(asm)
  lines, asm = _emit(gfx1250_iim, assembler, **_PLAIN)
  assert _prefetches(asm) and "_PGLE1_" in _first_name(asm)


def _first_name(asm):
  return re.search(r"^\.amdhsa_kernel (\S+)", asm, re.M).group(1)


_AUTO_ENTRY = {"PrefetchGL2Entry": -1, "ClusterDim": [2, 1], "ClusterAIDMapping": -1, "StaggerU": 0}


def test_auto_is_on_where_a_cluster_barrier_follows(gfx1250_iim, assembler):
  """PrefetchGL2Entry=-1 resolves into 1 (kernel name _PGLE1_) on a cluster kernel, at entry and after the tile setup:
  the code of PrefetchGL2Entry=1, with its prefetcher checks. A kernel without clusters or a persistent one resolves
  into 0: the code and the name of PrefetchGL2Entry=0."""
  for overrides in (_AUTO_ENTRY, dict(_AUTO_ENTRY, ClusterAIDMapping=-2)):
    lines, asm = _emit(gfx1250_iim, assembler, **overrides)
    assert _prefetches(asm) and "_PGLE1_" in _first_name(asm) and "prefetches neither A nor B: skip" in asm
    assert _emit(gfx1250_iim, assembler, **dict(overrides, PrefetchGL2Entry=1))[1] == asm
  for overrides in ({"ClusterDim": [1, 1]},
                    {"ClusterDim": [2, 1], "ClusterAIDMapping": -1, "TileProcessingStrategy": "StreamK",
                     "WorkAssignment": "StaticGrid", "GlobalSplitU": 0, "PrefetchGlobalRead": 1}):
    off = _emit(gfx1250_iim, assembler, **dict(overrides, PrefetchGL2Entry=0))[1]
    assert _emit(gfx1250_iim, assembler, **dict(overrides, PrefetchGL2Entry=-1))[1] == off, overrides


@pytest.mark.parametrize("m, n, b, gsu, expected", [
  (1024, 1024, 1, 1, "prefetch"),
  (640 * 128 * 128 + 1, 1, 1, 1, "prefetch"),        # no bound on the tiles
  (1 << 16, 1 << 16, 1, 1, "prefetch"),              # M * N = 2^32
  (1 << 20, 1 << 10, 1 << 4, 1, "prefetch"),
  (1024, 1024, 1, 2, "skip"),
  (1024, 1024, 1, 0x4001, "prefetch"),               # GSU 1 with the flags above the GSU field
])
def test_auto_skips_a_gsu_other_than_1(gfx1250_iim, assembler, m, n, b, gsu, expected):
  """Auto mode skips the block for a runtime GSU > 1, at entry in the guard, after the tile setup ahead of the address
  work; the number of tiles does not bound it (work-group 0 prefetches both: the block run on the emulator)."""
  for overrides in (_AUTO_ENTRY, dict(_AUTO_ENTRY, ClusterAIDMapping=-2)):
    lines, asm = _emit(gfx1250_iim, assembler, **overrides)
    assert "_MT128x128x" in _first_name(asm)
    cd = tuple(overrides["ClusterDim"]) if overrides["ClusterAIDMapping"] == -1 else (1, 1)
    out = _runBlock(asm, 128, (128, 128), 64, {"A": True, "B": True}, 2, m, n, 64, b, (0, 0, 0), cd, gsu=gsu)
    assert ("prefetch" if out else "skip") == expected, overrides


def test_entry_after_the_cluster_id_getreg(gfx1250_iim, assembler):
  """A cluster kernel without a remap prefetches right after the cluster_id s_getreg, with the work-group ids from
  ttmp, and moves the "Disable WMMA arb stall" s_setreg behind the first tensor load, to ShadowInitStart."""
  lines, asm = _emit(gfx1250_iim, assembler, ClusterDim=[2, 1], ClusterAIDMapping=-1, StaggerU=0)
  getreg = _first(lines, r"^s_getreg_b32 .*hwreg\((HW_REG_IB_STS2|28), ?6, ?4\)")
  guard = _first(lines, r"^s_cbranch_scc1 label_PGLE_Done\w*$", getreg)
  assert getreg < guard < min(_prefetches(asm))
  assert "ttmp9" in "\n".join(lines[getreg:guard])
  shadow = _first(lines, r"^label_ShadowInitStart:")
  arb = [i for i, line in enumerate(asm.splitlines()) if "Disable WMMA arb stall" in line]
  assert arb and min(arb) > shadow > _first(lines, r"^tensor_load_to_lds ")
  _assertBlockAheadOfFirstTensorLoad(lines, asm)


def test_entry_addresses_the_work_groups_batch(gfx1250_iim, assembler):
  """At entry a batched kernel prefetches from its batch: SADDR = Address + ttmp7[31:16] * batch stride * bpe,
  64-bit; the block no longer skips batches other than 0."""
  lines, asm = _emit(gfx1250_iim, assembler, ClusterDim=[2, 1], ClusterAIDMapping=-1, StaggerU=0)
  getreg = _first(lines, r"^s_getreg_b32 .*hwreg\((HW_REG_IB_STS2|28), ?6, ?4\)")
  batches = [i for i in range(getreg, min(_prefetches(asm))) if re.match(r"^s_lshr_b32 s\d+, ttmp7, 0x10$", lines[i])]
  assert len(batches) == 1
  batch = re.match(r"^s_lshr_b32 (s\d+), ", lines[batches[0]]).group(1)
  for tc in "AB":
    pf = _prefetches(asm, tc)
    lo, hi = map(int, re.search(r"_prefetch_b8 v\d+, s\[(\d+):(\d+)\]", lines[pf[0]]).groups())
    assert lo % 2 == 0 and hi == lo + 1
    addc = _last(lines, r"^s_addc_u32 s%u, s%u, s\[sgprAddress%s\+1\]$" % (hi, hi, tc), pf[0])
    add = _last(lines, r"^s_add_u32 s%u, s%u, s\[sgprAddress%s\+0\]$" % (lo, lo, tc), addc)
    mulHi = _last(lines, r"^s_mul_hi_u32 s%u, %s, s\[sgprStrides%s\+1\]$" % (hi, batch, tc), add)
    mul = _last(lines, r"^s_mul_i32 s%u, %s, s\[sgprStrides%s\+1\]$" % (lo, batch, tc), add)
    assert getreg < batches[0] < min(mul, mulHi) < add < addc < pf[0]
    assert all(re.search(r"s\[%u:%u\]" % (lo, hi), lines[i]) for i in pf)
  assert "batch other than 0" not in asm
  # ttmp7 = cluster_z (the batch) << 16 | cluster_y: the block reads its halves only
  block = range(getreg, _first(lines, r"^label_PGLE_Done\w*:$", getreg))
  reads = [lines[i] for i in block if "ttmp7" in lines[i]]
  assert reads and all(re.match(r"^s_(lshr_b32 s\d+, ttmp7, 0x10|and_b32 s\d+, (0xffff, ttmp7|ttmp7, 0xfff8))$", r)
                       for r in reads)


def test_runtime_gsu_skips_the_block(gfx1250_iim, assembler):
  """A kernel with a runtime GSU skips the block for GSU > 1, ahead of the first prefetch: at entry, where WorkGroup1
  still holds the GSU split, and after the tile setup."""
  for overrides, guarded in (({"ClusterDim": [2, 1], "ClusterAIDMapping": -1}, True),
                             ({"ClusterDim": [2, 1], "ClusterAIDMapping": -2}, True)):
    lines, asm = _emit(gfx1250_iim, assembler, StaggerU=0, **overrides)
    first = min(_prefetches(asm))
    gsu = [i for i in range(first) if re.match(r"^s_bfe_u32 s\d+, s\[sgprGSU\], 0x[0-9a-f]+$", lines[i])]
    assert len(gsu) == guarded, overrides


def test_device_scalar_alpha_passes_the_alpha_guard(gfx1250_iim, assembler):
  """With a device scalar alpha (ArgType bit 9) the host passes A and B for any K != 0 and the inline alpha is
  not the alpha: the block tests the bit, set ahead of it, and branches past the alpha == 0 guard."""
  lines, asm = _emit(gfx1250_iim, assembler, ClusterDim=[2, 1], ClusterAIDMapping=-1, StaggerU=0,
                     ProblemType={"UseScaleAlphaVec": 5})
  first = min(_prefetches(asm))
  bit = _last(lines, r"^s_bitcmp1_b32 s\[sgprArgType\], 9$", first)
  alpha = _last(lines, r"^s_and_b32 (s\d+), s\[sgprAlpha\], 0x7fffffff$", bit)
  reg = re.match(r"^s_and_b32 (s\d+),", lines[alpha]).group(1)
  sel = _first(lines, r"^s_cselect_b32 %s, 1, %s$" % (reg, reg), bit)
  assert alpha < bit < sel < first
  saved = _last(lines, r"^s_or_b32 s\[sgprArgType\], s\d+, s\d+$", bit)
  assert "save scalar alpha in ArgType bit 9" in asm.splitlines()[saved - 1]
  lines, asm = _emit(gfx1250_iim, assembler, ClusterDim=[2, 1], ClusterAIDMapping=-1, StaggerU=0)
  assert not [i for i in range(min(_prefetches(asm))) if lines[i] == "s_bitcmp1_b32 s[sgprArgType], 9"]


def test_grouped_gemm_prefetches_after_its_arguments(gfx1250_iim, assembler):
  """A grouped GEMM reloads the arguments of the GEMM its work-group belongs to (ArgType 1 or 2) and waits for
  them ahead of the tile setup; the block follows it and skips only ArgType 3."""
  lines, asm = _emit(gfx1250_iim, assembler, ClusterDim=[2, 1], ClusterAIDMapping=-1, StaggerU=0,
                     ProblemType={"GroupedGemm": True, "SupportUserArgs": True})
  first = min(_prefetches(asm))
  text = asm.splitlines()
  wait = _last(text, r"wait for grouped gemm kern args", first)
  found = _last(lines, r"^label_LoadExternalStructEnd:$", wait)
  guard = _last(text, r"ArgType 3 \(pointer arrays\): skip", first)
  assert found < wait < guard < first
  assert re.match(r"^s_cmp_eq_u32 s\d+, 3$", lines[guard - 1]) and re.match(r"^s_cselect_b32 s\d+, 1, 0$", lines[guard])
  assert not [i for i in range(wait, first) if lines[i].startswith(("s_load", "s_buffer_load"))]


def test_subtile_prefetches_from_the_saved_bases(gfx1250_iim, assembler):
  """The subtile body advances AddressA/B in place: the block takes the bases saved ahead of it, AddressABase /
  AddressBBase."""
  lines, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 2, 2, 4, 1], UseSubtileImpl=True,
                     ClusterDim=[2, 1], ClusterAIDMapping=-1, StaggerU=0,
                     DepthU=128, PrefetchGlobalRead=1, LDSTrInst=True, SourceSwap=True, ScheduleIterAlg=3,
                     ClusterLocalRead=0, ForceDisableShadowInit=True)
  saved = _first(lines, r"^s_mov_b64 s\[sgprAddressABase:")
  block = range(min(_prefetches(asm)) - 80, max(_prefetches(asm, "B")) + 1)
  text = "\n".join(lines[i] for i in block)
  assert saved < block[0]
  assert "sgprAddressABase" in text and "sgprAddressBBase" in text
  assert not re.search(r"sgprAddress[AB](\+|:|\])", text)


@pytest.mark.parametrize("transA, transB", [(True, False), (False, False), (False, True), (True, True)])
def test_four_transposes(gfx1250_iim, assembler, transA, transB):
  """TN, NN, NT and TT: a tile of A or B past the matrix skips the work-group (one check a tensor); the tile of a
  K-contiguous tensor is MacroTile rows of DepthU elements, the SADDR 64-bit, and K-tile 1 is an instruction offset of
  one row; the tile of an M /
  N-contiguous one is DepthU rows of K, MacroTile elements each, starting at the work-group's first element, its
  offset T 64-bit (subtracted from the extent E with a borrow, added to the SADDR with a carry), and K-tile 1 moves the
  SADDR by DepthU rows."""
  lines, asm = _emit(gfx1250_iim, assembler, ClusterDim=[2, 1], ClusterAIDMapping=-2, StaggerU=0, DepthU=128,
                     LDSTrInst=not (transA and not transB),
                     ProblemType={"TransposeA": transA, "TransposeB": transB})
  text = asm.splitlines()
  start = min(_prefetches(asm, "A")) - 200
  for tc, kContig in (("A", transA), ("B", not transB)):
    pf0, pf1 = _prefetches(asm, tc, 0), _prefetches(asm, tc, 1)
    assert pf0 and pf1
    head = "\n".join(text[max(start, 0):pf0[0]])
    if kContig:
      assert all(re.search(r"offset:256 ", text[i]) for i in pf1)
    else:
      assert all("offset:" not in text[i] for i in pf1)
      move = _last(text, r"SADDR \+ DepthU rows", pf1[0])
      assert pf0[-1] < move < pf1[0]
      assert re.search(r"s_mul_i32 s\d+, s\[sgprWorkGroup%u\], \d+ +// first element of the tile" % (tc == "B"), head)
  mContig = (not transA) + transB
  assert len(re.findall(r"^s_subb_u32 .*// E - T$", asm, re.M)) == mContig
  assert len(re.findall(r"^s_add_u32 s\d+, s(\d+|\[sgprAddress[AB]\+0\]), s\d+ +// (SADDR )?\+ T$", asm, re.M)) == mContig
  assert len(re.findall(r"^s_cselect_b32 s\d+, 0, s(\d+|\[sgprSizesSum\+0\]) +// the tile starts past the matrix: skip$",
                        asm, re.M)) == 2
  _assertBlockAheadOfFirstTensorLoad(lines, asm)


def test_entry_m_contiguous_a(gfx1250_iim, assembler):
  """NN at entry: the work-group's first M element comes from ttmp9 and the compile-time ClusterDim, the SADDR pair
  is allocated for a kernel of any batch count, and K-tile 1 of A moves the SADDR by DepthU rows."""
  lines, asm = _emit(gfx1250_iim, assembler, ClusterDim=[2, 1], ClusterAIDMapping=-1, StaggerU=0, LDSTrInst=True,
                     DepthU=128, ProblemType={"TransposeA": False, "TransposeB": False})
  text = asm.splitlines()
  getreg = _first(lines, r"^s_getreg_b32 .*hwreg\((HW_REG_IB_STS2|28), ?6, ?4\)")
  pf0, pf1 = _prefetches(asm, "A", 0), _prefetches(asm, "A", 1)
  assert getreg < min(pf0) < min(pf1)
  elem = _last(text, r"// first element of the tile", pf0[0])
  assert getreg < elem and "ttmp9" in "\n".join(lines[getreg:elem])
  assert pf0[-1] < _last(text, r"SADDR \+ DepthU rows", pf1[0]) < pf1[0]
  lo, hi = map(int, re.search(r"_prefetch_b8 v\d+, s\[(\d+):(\d+)\]", lines[pf0[0]]).groups())
  assert lo % 2 == 0 and hi == lo + 1
  _assertBlockAheadOfFirstTensorLoad(lines, asm)


_MXF4 = dict(DepthU=256, StaggerU=0,
             ProblemType={"DataType": "F4", "MacDataTypeA": "F4", "MacDataTypeB": "F4", "DestDataType": "s",
                          "MXBlockA": 32, "MXBlockB": 32, "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"})


@pytest.mark.parametrize("cluster", [False, True])  # True: at entry; False: after the tile setup (the cluster remap)
def test_mxf4_prefetches_the_scales(gfx1250_iim, assembler, cluster):
  """MXF4 TN: a K-tile row of A / B is DepthU / 2 bytes, and an odd ld skips the tensor (its rows start inside a
  byte). Per K group of MatrixInstK the block prefetches the tile's scale rows of MXSA / MXSB: a K group pitch of
  ceil(Size / MXBlockFree) * mxUnit bytes, the scales of the work-group's batch (one-byte scales: the batch stride is
  in bytes), K-tiles 0 and 1, ahead of the first tensor load. At entry the batch is ttmp7[31:16]."""
  # MT64x64x512: a K-tile row of a line (256 F4 bytes) and a K-tile of 2^21, so K-tile 1 is prefetched (numTiles).
  lines, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 128, 1, 1, 2, 2, 2, 2],
                     ClusterDim=[2, 1], ClusterAIDMapping=-1 if cluster else -2, **dict(_MXF4, DepthU=512))
  text = asm.splitlines()
  for tc in "AB":
    odd = _first(lines, r"^s_bitcmp1_b32 s\[sgprStrides%s\+0\], 0$" % tc)
    assert re.match(r"^s_cbranch_scc1 label_PGLE_End%s\w*$" % tc, lines[odd + 1])
    assert _last(lines, r"^s_lshr_b32 s\d+, s\[sgprStrides%s\+0\], 1$" % tc, odd) < odd
    assert odd < min(_prefetches(asm, tc))
  for tc, size in (("MXSA", 0), ("MXSB", 1)):
    pf0, pf1 = _prefetches(asm, tc, 0), _prefetches(asm, tc, 1)
    assert len(pf0) == len(pf1) == 1
    pitch = _last(text, r"%s K group pitch" % tc, pf0[0])
    assert re.match(r"^s_mul_i32 s\d+, s\[sgprSizesFree\+%u\], 4$" % size, lines[pitch])
    lo, hi = map(int, re.search(r"_prefetch_b8 v\d+, s\[(\d+):(\d+)\]", lines[pf0[0]]).groups())
    add = _last(lines, r"^s_add_u32 s%u, s%u, s\[sgprAddress%s\+0\]$" % (lo, lo, tc), pf0[0])
    mul = _last(lines, r"^s_mul_i32 s%u, (s\d+|s\[sgprWorkGroup2\]), s\[sgprStrides%s\+1\]$" % (lo, tc), add)
    batch = re.match(r"^s_mul_i32 s\d+, (\S+),", lines[mul]).group(1)
    assert pitch < pf0[0] and mul < add < pf0[0] < _last(text, r"SADDR \+ a K-tile", pf1[0]) < pf1[0]
    if cluster:
      # the batch, ttmp7[31:16], computed once ahead of the first SADDR
      assert _last(lines, r"^s_lshr_b32 %s, ttmp7, 0x10$" % re.escape(batch), mul) < mul
    else:
      assert batch == "s[sgprWorkGroup2]"
  assert max(_prefetches(asm, "MXSB", 1)) < _first(lines, r"^tensor_load_to_lds ")
  _assertBlockAheadOfFirstTensorLoad(lines, asm)


def test_auto_off_for_mxf4(gfx1250_iim, assembler):
  """MXF4 TN is not in AUTO_KINDS (its kernels with the block ran slower where the block is skipped): auto emits the
  kernel of 0, name included; 1 still emits the block."""
  mx = dict(mi=[16, 16, 128, 1, 1, 4, 4, 2, 2], ClusterDim=[2, 1], ClusterAIDMapping=-1, **_MXF4)
  _, asmA = _emit(gfx1250_iim, assembler, PrefetchGL2Entry=-1, **mx)
  _, asm0 = _emit(gfx1250_iim, assembler, PrefetchGL2Entry=0, **mx)
  _, asm1 = _emit(gfx1250_iim, assembler, PrefetchGL2Entry=1, **mx)
  assert asmA == asm0 and "PGLE" not in _first_name(asmA)
  assert "_PGLE1_" in _first_name(asm1) and _prefetches(asm1, "MXSA")


def test_auto_prefetches_two_k_tiles_without_a_tile_bound(gfx1250_iim, assembler):
  """An auto kernel of PrefetchGlobalRead 2, MacroTile0 128 and DepthU 128 prefetches two K-tiles, one of DepthU 64
  only the first; no bound on the number of tiles."""
  lines, asm = _emit(gfx1250_iim, assembler, **dict(_AUTO_ENTRY, DepthU=128))
  assert "tiles: skip" not in asm and _prefetches(asm, "A", 1)
  lines, asm = _emit(gfx1250_iim, assembler, **_AUTO_ENTRY)
  assert _prefetches(asm, "A", 0) and not _prefetches(asm, "A", 1) and "K-tile 1" not in asm


def test_auto_off_for_an_unmeasured_type(gfx1250_iim, assembler):
  """FP16 is not measured: auto emits the kernel of 0, name included; 1 still emits the block."""
  half = dict(ProblemType={"DataType": "H", "MacDataTypeA": "H", "MacDataTypeB": "H", "DestDataType": "H"})
  _, asmA = _emit(gfx1250_iim, assembler, **dict(_AUTO_ENTRY, **half))
  _, asm0 = _emit(gfx1250_iim, assembler, **dict(_AUTO_ENTRY, PrefetchGL2Entry=0, **half))
  lines1, asm1 = _emit(gfx1250_iim, assembler, **dict(_AUTO_ENTRY, PrefetchGL2Entry=1, **half))
  assert "HHS" in _first_name(asm0) and asmA == asm0 and "PGLE" not in _first_name(asmA)
  assert "_PGLE1_" in _first_name(asm1) and _prefetches(asm1, "A")


# --- resolution of the input value ----------------------------------------------------------------------------


@pytest.mark.parametrize("value, overrides, expected, rejected", [
  (-1, {}, 1, False),
  (-1, {"ClusterDim": [1, 1]}, 0, False),
  (2, {}, 2, True),                                  # no other value
  (-1, {"enableTDMB": False}, 0, False),             # auto: off where unsupported, not rejected
  (0, {}, 0, False),
  (1, {}, 1, False),
  (1, {"ClusterDim": [1, 1]}, 1, True),                # 1: rejected without clusters (no benefit now)
  (1, {"enableTDMB": False}, 1, True),               # 1: rejected where unsupported
  (-1, {"FusedA2A": "GemmA2A"}, 0, False),           # not measured: off for auto, 1 still on
  (1, {"FusedA2A": "GemmA2A"}, 1, False),
  (-1, {"UseSubtileImpl": True}, 0, False),
  (1, {"UseSubtileImpl": True}, 1, False),
])
def test_resolve(value, overrides, expected, rejected):
  """-1 is an input only: resolve() turns it into 1 where the auto rule takes the kernel, else into 0 (fused all-to-all
  and subtile kernels were not measured); 1 stays, with the reason it cannot be generated; other values are rejected."""
  isa, state = _rejectState(**dict({"ClusterDim": [2, 1], "TileProcessingStrategy": "None", "PrefetchGL2Entry": value},
                                   **overrides))
  reason = GL2EntryPrefetch.resolve(state, isa, LINE)
  assert state["PrefetchGL2Entry"] == expected and (reason is not None) == rejected


@pytest.mark.parametrize("overrides", [{"ProblemType": {"FusedA2A": "GemmA2A"}}, {"UseSubtileImpl": True}])
def test_auto_off_for_fused_a2a_and_subtile_kernels(gfx1250_iim, assembler, overrides):
  """A TN BF16 cluster kernel with a fused all-to-all or the subtile body resolves -1 into 0; 1 keeps the block."""
  from tensilelite.SolutionStructs.Solution import Solution
  for value, expected in ((-1, 0), (1, 1)):
    sol = Solution(_params(gfx1250_iim, **dict(_AUTO_ENTRY, PrefetchGL2Entry=value, **overrides)), False, True, False,
                   assembler, gfx1250_iim)
    assert sol["Valid"] and sol["PrefetchGL2Entry"] == expected, value


@pytest.mark.parametrize("overrides, expected", [
  (_AUTO_ENTRY, 1),
  (dict(_AUTO_ENTRY, ClusterDim=[1, 1]), 0),
  (dict(_AUTO_ENTRY, LDSTrInst=True, ProblemType={"TransposeA": False}), 0),
  (dict(_AUTO_ENTRY, PrefetchGL2Entry=1, LDSTrInst=True, ProblemType={"TransposeA": False}), 1),
])
def test_pre_derived_solution_resolves_the_input(gfx1250_iim, assembler, overrides, expected):
  """A solution loaded with AssignedDerivedParameters=True (--solution-pool) skips the derivation; its PrefetchGL2Entry,
  absent from a logic file that predates it (the default -1), is resolved there as well: the same value and kernel as
  the derived solution."""
  from tensilelite.SolutionStructs.Solution import Solution
  derived = Solution(_params(gfx1250_iim, **overrides), False, True, False, assembler, gfx1250_iim)
  assert derived["Valid"] and derived["PrefetchGL2Entry"] == expected
  state = dict(derived._state)
  if overrides["PrefetchGL2Entry"] == -1:
    del state["PrefetchGL2Entry"]
  else:
    state["PrefetchGL2Entry"] = overrides["PrefetchGL2Entry"]
  state["AssignedDerivedParameters"] = True
  loaded = Solution(state, False, True, False, assembler, gfx1250_iim)
  assert loaded["PrefetchGL2Entry"] == expected
  _, asm = emit_asm(gfx1250_iim, assembler, state)
  assert asm and bool(_prefetches(asm)) == (expected > 0)


@pytest.mark.parametrize("overrides, reason", [
  ({"ClusterDim": [1, 1]}, "requires clusters"),
  ({"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid", "GlobalSplitU": 0, "PrefetchGlobalRead": 1},
   "persistent"),
  ({"GlobalSplitU": 64}, "GlobalSplitU > 1"),
])
def test_forced_on_rejects_kernels_without_a_benefit(gfx1250_iim, assembler, capsys, overrides, reason):
  """PrefetchGL2Entry=1 rejects a kernel without clusters, a persistent one and a compile-time GSU > 1 (the block has
  no benefit there now); -1 resolves them into 0."""
  from tensilelite.SolutionStructs.Solution import Solution
  for value in (1, -1):
    capsys.readouterr()
    sol = Solution(_params(gfx1250_iim, **dict(_PLAIN, PrefetchGL2Entry=value, **overrides)), False, True, False,
                   assembler, gfx1250_iim)
    if value == 1:
      assert not sol["Valid"] and reason in capsys.readouterr().out
    else:
      assert sol["Valid"] and sol["PrefetchGL2Entry"] == 0


@pytest.mark.parametrize("value, expected", [(-1, 0), (1, 1)])
def test_resolved_once_depthu_is_final(gfx1250_iim, assembler, value, expected):
  """PrefetchGL2Entry is resolved, and 1 checked, once DepthU is final: a TN MXF4 cluster kernel of DepthU -1 (auto
  resolves it into 0: MXF4 is not in AUTO_KINDS)."""
  from tensilelite.SolutionStructs.Solution import Solution
  sol = Solution(_params(gfx1250_iim, mi=[16, 16, 128, 1, 1, 4, 4, 2, 2],
                         **dict(_MXF4, DepthU=-1, PrefetchGL2Entry=value, ClusterDim=[2, 1], ClusterAIDMapping=-1)),
                 False, True, False, assembler, gfx1250_iim)
  assert sol["Valid"] and sol["DepthU"] > 0 and sol["PrefetchGL2Entry"] == expected


def test_gfx1250_names_carry_pgle1_when_on(gfx1250_iim, assembler):
  """A gfx1250 name carries PGLE1 when the block is on and nothing when it is off: 0 and an auto 0 give the name of a
  kernel without the parameter. A logic file's solution that holds the input -1 or lacks the key, with the raw
  ProblemType merge_library and geko name it with, is named as the library build resolves it. Other architectures
  leave the key out."""
  from copy import deepcopy
  from tensilelite.SolutionStructs.Naming import getKernelNameMin, getSolutionNameMin
  from tensilelite.SolutionStructs.Problem import problemTypeToEnum
  from tensilelite.SolutionStructs.Solution import Solution
  for overrides, resolved in ((_AUTO_ENTRY, 1), (dict(_AUTO_ENTRY, ClusterDim=[1, 1]), 0)):
    sol = Solution(_params(gfx1250_iim, **overrides), False, True, False, assembler, gfx1250_iim)
    assert sol["Valid"] and sol["PrefetchGL2Entry"] == resolved
    names = (getSolutionNameMin(sol._state, False), getKernelNameMin(sol._state, False))
    assert all(("_PGLE1_" in name) == bool(resolved) and "PGLE0" not in name for name in names), names
    pt = deepcopy(sol["ProblemType"].state)
    problemTypeToEnum(pt)
    raw = dict(sol._state, ProblemType=pt, ISA=list(sol["ISA"]))
    for loaded in (dict(raw, PrefetchGL2Entry=-1), {k: v for k, v in raw.items() if k != "PrefetchGL2Entry"}):
      assert (getSolutionNameMin(loaded, False), getKernelNameMin(loaded, False)) == names
    off = Solution(_params(gfx1250_iim, **dict(overrides, PrefetchGL2Entry=0)), False, True, False, assembler,
                   gfx1250_iim)
    assert off["Valid"] and (getKernelNameMin(off._state, False) == names[1]) == (not resolved)
    assert "PGLE" not in getSolutionNameMin(dict(sol._state, ISA=(9, 5, 0)), False)


# --- the emitted block, run on problems ------------------------------------------------------------------------


class _Block:
  """Runs the emitted PrefetchGL2Entry block (all lanes) on given sgprs: its SALU, VALU and prefetches, from its first
  line (at entry the cluster_id s_getreg's next one, elsewhere label_PGLE_Begin_*) to label_PGLE_Done. A register no
  instruction of the run wrote, or that an instruction outside the block's set wrote, is unknown (None): a branch or a
  prefetch on it fails. run() returns None when the block prefetches nothing, else the prefetches as (tensor, K-tile,
  addresses); self.exec holds EXEC at the block's end."""

  def __init__(self, asm, numThreads):
    self.raw = asm.splitlines()
    self.lines = [line.split("//")[0].strip() for line in self.raw]
    hdr = next((i for i, line in enumerate(self.raw) if "PrefetchGL2Entry: GL2 prefetch" in line and "(Entry)" in line),
               None)
    if hdr is not None:
      self.start = max(i for i in range(hdr) if re.match(r"^s_getreg_b32 s\d+, hwreg\((HW_REG_IB_STS2|28), ?6, ?4\)",
                                                          self.lines[i])) + 1
    else:
      self.start = next(i for i, line in enumerate(self.lines) if re.match(r"^label_PGLE_Begin_\w+:$", line)) + 1
    self.done = next(i for i in range(self.start, len(self.lines)) if re.match(r"^label_PGLE_Done\w*:$", self.lines[i]))
    self.guard = next(i for i in range(self.start, self.done)
                      if re.match(r"^s_cbranch_scc1 label_PGLE_Done\w*$", self.lines[i]) and self.raw[i].rstrip().endswith("// skip"))
    # At entry the guard reads the raw ArgType first (src0 of its first line naming ArgType).
    self.rawArg = None
    if hdr is not None:
      first = next(i for i in range(self.start, self.done) if "ArgType" in self.raw[i].partition("//")[2]
                   and self.lines[i].startswith(("s_or_b32", "s_mov_b32")))
      self.rawArg = [o.strip() for o in self.lines[first].partition(" ")[2].split(",")][1]
    self.labels = {line[:-1]: i for i, line in enumerate(self.lines) if re.match(r"^\w+:$", line)}
    self.syms = {}
    for line in self.lines[:self.start]:
      m = re.match(r"^\.set (\w+), (\d+)$", line)
      if m:
        self.syms[m.group(1)] = int(m.group(2))
    self.msb = next((int(self.lines[i].split()[1], 0) for i in range(self.start - 1, -1, -1)
                     if self.lines[i].startswith("s_set_vgpr_msb ")), 0)
    self.n = numThreads

  def _sidx(self, op):
    m = re.match(r"^s\[(\w+?)(?:\+(\d+))?(?::\d+)?\]$", op)
    if m:
      return int(m.group(1)) if m.group(1).isdigit() else self.syms[m.group(1)] + int(m.group(2) or 0)
    m = re.match(r"^s(\d+)$", op)
    return int(m.group(1)) if m else (op if op.startswith("ttmp") else None)

  def _rs(self, op):
    i = self._sidx(op)
    return (int(op, 0) & M32) if i is None else self.s.get(i)

  def _vidx(self, op, msb):
    m = re.match(r"^v(\d+)$", op) or re.match(r"^v\[(\w+)([+-]\d+)?\]$", op)
    if not m:
      return None
    base = int(m.group(1)) if m.group(1).isdigit() else self.syms[m.group(1)]
    return base + int((m.groups() + (None,))[1] or 0) + 256 * msb

  def _rv(self, op, msb):
    i = self._vidx(op, msb)
    if i is None:
      x = self._rs(op)
      return None if x is None else [x] * self.n
    return self.v.get(i)

  def run(self, sgprs, argType=0):
    signed = lambda x: x - (1 << 32) if x & 0x80000000 else x
    self.s = {self._sidx(k if k.startswith("ttmp") else "s[%s]" % k): v & M32 for k, v in sgprs.items()
              if k.startswith("ttmp") or k.split("+")[0] in self.syms}
    self.v = {self.syms["vgprSerial"]: list(range(self.n))}
    if self.rawArg is not None:
      # At entry: the raw ArgType, and v0 still holds the work-item id (a copy may read it for Serial).
      self.s[self._sidx(self.rawArg)] = argType
      self.v.setdefault(0, list(range(self.n)))
    x = self.msb & 0xff
    msb, scc, out, i = [x & 3, (x >> 2) & 3, (x >> 4) & 3, (x >> 6) & 3], 0, [], self.start
    while i < self.done:
      line, self.cur = self.lines[i], self.raw[i]
      i += 1
      if not line or line.endswith(":") or line.startswith(("/*", ".", "s_wait", "s_delay_alu", "s_nop")):
        continue
      mn, _, rest = line.partition(" ")
      ops = [o.strip() for o in rest.split(",")]
      if mn == "s_set_vgpr_msb":
        x = int(ops[0], 0) & 0xff
        msb = [x & 3, (x >> 2) & 3, (x >> 4) & 3, (x >> 6) & 3]
      elif mn in ("s_branch", "s_cbranch_scc0", "s_cbranch_scc1"):
        assert mn == "s_branch" or scc is not None, "branches on an unknown value: %s" % self.cur
        if mn == "s_branch" or scc == (mn == "s_cbranch_scc1"):
          i = self.labels[ops[0]]
      elif mn.startswith("s_cmp_"):
        a, b = self._rs(ops[0]), self._rs(ops[1])
        scc = None if a is None or b is None else \
            int({"eq": a == b, "lg": a != b, "gt": a > b, "lt": a < b, "ge": a >= b, "le": a <= b}[mn.split("_")[2]])
      elif mn == "s_bitcmp1_b32":
        a, b = self._rs(ops[0]), self._rs(ops[1])
        scc = None if a is None or b is None else (a >> (b & 31)) & 1
      elif mn.endswith("_prefetch_b8"):
        m = re.match(r"^(\S+), (s\[\d+:\d+\])(?: offset:(-?\w+))?", rest)
        assert m, "a prefetch without SADDR: %s" % self.cur
        b, va = self._sidx(m.group(2)), self._rv(m.group(1), msb[0])
        assert None not in (self.s.get(b), self.s.get(b + 1), va), "a prefetch on unknown values: %s" % self.cur
        base, off = self.s[b] | (self.s[b + 1] << 32), int(m.group(3) or "0", 0)
        tag = re.search(r"K-tile (\d) of (\w+)", self.cur)
        out.append((tag.group(2), int(tag.group(1)), [base + signed(x) + off for x in va]))
      elif mn.startswith("v_"):
        a = [self._rv(o, msb[k]) for k, o in enumerate(ops[1:])]
        fn = {"v_mul_u32_u24": lambda x, y: (x & 0xffffff) * (y & 0xffffff),
              "v_mad_u32_u24": lambda x, y, z: (x & 0xffffff) * (y & 0xffffff) + z,
              "v_med3_i32": lambda x, y, z: sorted((signed(x), signed(y), signed(z)))[1],
              "v_min_i32": lambda x, y: min(signed(x), signed(y)),
              "v_add_nc_u32": lambda x, y: x + y, "v_add_u32": lambda x, y: x + y, "v_and_b32": lambda x, y: x & y,
              "v_sub_nc_u32": lambda x, y: x - y, "v_sub_u32": lambda x, y: x - y,
              "v_lshrrev_b32": lambda x, y: y >> (x & 31), "v_lshlrev_b32": lambda x, y: y << (x & 31),
              "v_mov_b32": lambda x: x}.get(mn)
        d = self._vidx(ops[0], msb[3])
        if d is not None:
          self.v[d] = None if fn is None or None in a else [fn(*lane) & M32 for lane in zip(*a)]
      elif mn in ("s_lshl_b64", "s_lshr_b64"):
        d, j, sh = self._sidx(ops[0]), self._sidx(ops[1]), self._rs(ops[2])
        lo, hi = self.s.get(j), self.s.get(j + 1)
        if None in (lo, hi, sh):
          self.s[d] = self.s[d + 1] = scc = None
          continue
        x = lo | (hi << 32)
        x = (x << (sh & 63)) & ((1 << 64) - 1) if mn == "s_lshl_b64" else x >> (sh & 63)
        self.s[d], self.s[d + 1], scc = x & M32, x >> 32, int(x != 0)
      else:
        d, a = self._sidx(ops[0]), [self._rs(o) for o in ops[1:]]
        carry = mn in ("s_addc_u32", "s_subb_u32", "s_cselect_b32")
        if None in a or (carry and scc is None):
          self.s[d] = None
          if mn not in ("s_mov_b32", "s_mul_i32", "s_mul_hi_u32", "s_cselect_b32"):
            scc = None
          continue
        if mn in ("s_add_u32", "s_addc_u32", "s_sub_u32", "s_subb_u32"):
          r = a[0] + a[1] + scc if mn == "s_addc_u32" else a[0] - a[1] - scc if mn == "s_subb_u32" else \
              a[0] + a[1] if mn == "s_add_u32" else a[0] - a[1]
          scc = int(r > M32 or r < 0)
        elif re.match(r"^s_lshl\d_add_u32$", mn):
          r = (a[0] << int(mn[6])) + a[1]
          scc = int(r > M32)
        else:
          fn = {"s_mov_b32": lambda: a[0], "s_and_b32": lambda: a[0] & a[1], "s_or_b32": lambda: a[0] | a[1],
                "s_lshl_b32": lambda: a[0] << (a[1] & 31), "s_lshr_b32": lambda: a[0] >> (a[1] & 31),
                "s_mul_i32": lambda: a[0] * a[1], "s_mul_hi_u32": lambda: (a[0] * a[1]) >> 32,
                "s_add_i32": lambda: signed(a[0]) + signed(a[1]), "s_sub_i32": lambda: signed(a[0]) - signed(a[1]),
                "s_max_i32": lambda: max(signed(a[0]), signed(a[1])),
                "s_min_u32": lambda: min(a), "s_cselect_b32": lambda: a[0] if scc else a[1],
                "s_bfe_u32": lambda: (a[0] >> (a[1] & 31)) & ((1 << ((a[1] >> 16) & 0x7f)) - 1)}.get(mn)
          if fn is None:
            if d is not None:
              self.s[d] = None
            scc = None
            continue
          r = fn()
          if mn in ("s_and_b32", "s_or_b32", "s_lshl_b32", "s_lshr_b32", "s_bfe_u32"):
            scc = int(r & M32 != 0)
          elif mn in ("s_add_i32", "s_sub_i32", "s_max_i32", "s_min_u32"):
            scc = None
        self.s[d] = r & M32
    return out or None


_BASE = {"A": 1 << 40, "B": 1 << 41, "MXSA": 1 << 42, "MXSB": 1 << 43}


def _runBlock(asm, numThreads, mt, du, kContig, bpe, m, n, k, batches, wg, cd=(1, 1), mx=None, ldPad=0, argType=0, gsu=1,
              kIt=0, shift=None, ldPadB=None, skipped=()):
  """The block's prefetches for problem m x n x k (batches, ld = the contiguous extent + ldPad) and work-group
  wg = (WorkGroup0, WorkGroup1, batch), each checked to lie in the matrix (or the scales) of the work-group's batch;
  and the first line of every row of the work-group's first K-tile(s), and every line of its scale rows, prefetched.
  kIt: the first K-tile (StreamKLocalStart; StaggerUIter is 0); shift: bytes added to a tensor's address; ldPadB: B's
  ld pad (default ldPad); skipped: tensors the block skips (no prefetch, no rows to check), besides A for a cluster_y
  and B for a cluster_x past the first PREFETCH_OWNER_CLUSTERS (the kernel's ClusterDim; 1 without clusters)."""
  wg_ = re.search(r"^\.amdhsa_kernel \S+?_WG(\d+)_(\d+)_(\d+)_", asm, re.M)
  assert numThreads == int(wg_.group(1)) * int(wg_.group(2)) * int(wg_.group(3))
  cd_ = [int(c) for c in re.search(r"^\.amdhsa_kernel \S+?_CD(\d+)_(\d+)_", asm, re.M).groups()]
  skipped = set(skipped) | {tc for tc, idx in (("A", 1), ("B", 0))
                            if wg[idx] // cd_[idx] >= GL2EntryPrefetch.PREFETCH_OWNER_CLUSTERS}
  base = {tc: b + (shift or {}).get(tc, 0) for tc, b in _BASE.items()}
  ld, rows, bs, sizes = {}, {}, {}, {"A": m, "B": n}
  for tc in "AB":
    rows[tc], cont = (sizes[tc], k) if kContig[tc] else (k, sizes[tc])
    ld[tc] = cont + (ldPadB if tc == "B" and ldPadB is not None else ldPad)
    bs[tc] = ld[tc] * rows[tc]
  sgprs = {"sgprSizesFree+0": m, "sgprSizesFree+1": n, "sgprSizesFree+2": batches, "sgprSizesSum+0": k,
           "sgprAlpha": 0x3f800000, "sgprArgType": argType, "sgprGSU": gsu, "sgprStaggerUIter": 0,
           "sgprStreamKLocalStart": kIt,
           "sgprWorkGroup0": wg[0], "sgprWorkGroup1": wg[1], "sgprWorkGroup2": wg[2],
           "ttmp9": wg[0] // cd[0], "ttmp7": (wg[2] << 16) | (wg[1] // cd[1]),
           "ttmp6": (wg[0] % cd[0]) | ((wg[1] % cd[1]) << 4) | ((cd[0] - 1) << 12) | ((cd[1] - 1) << 16)}
  nbytes = lambda e: e * bpe if bpe >= 1 else (e + 1) // 2
  bounds = {}
  for tc in "AB":
    sgprs.update({"sgprAddress%s+0" % tc: base[tc] & M32, "sgprAddress%s+1" % tc: base[tc] >> 32,
                  "sgprStrides%s+0" % tc: ld[tc], "sgprStrides%s+1" % tc: bs[tc]})
    lo = base[tc] + nbytes(wg[2] * bs[tc])
    bounds[tc] = (lo, lo + (rows[tc] - 1) * nbytes(ld[tc]) + nbytes(k if kContig[tc] else sizes[tc]) - 1)
  for tc, (mik, mxUnit) in (mx or {}).items():
    pitch = sizes["A" if tc == "MXSA" else "B"] * mxUnit
    scaleBytes = -(-k // mik) * pitch
    sgprs.update({"sgprAddress%s+0" % tc: base[tc] & M32, "sgprAddress%s+1" % tc: base[tc] >> 32,
                  "sgprStrides%s+0" % tc: pitch, "sgprStrides%s+1" % tc: scaleBytes})
    lo = base[tc] + wg[2] * scaleBytes
    bounds[tc] = (lo, lo + scaleBytes - 1)
  out = _Block(asm, numThreads).run(sgprs, argType)
  if out is None:
    return None
  for tc, tile, addrs in out:
    lo, hi = bounds[tc]
    bad = [a for a in addrs if not lo <= a <= hi]
    assert not bad, "%s K-tile %u: %u lanes outside [%#x, %#x], e.g. %#x" % (tc, tile, len(bad), lo, hi, bad[0])
  # The line of every lane's chunk (one a line from the row's first byte, inside the row) of every row of the
  # work-group's first K-tile(s) is prefetched (the tiles here fit in one pass), and every line of the tile's scale rows.
  got = {(tc, a >> 8) for tc, _, addrs in out for a in addrs}
  tiles2 = re.search(r"_prefetch_b8 .*// K-tile 1 of [AB]$", asm, re.M) is not None
  tiles = [kIt, kIt + 1] if tiles2 and du < k - kIt * du else [kIt]
  assert not [tc for tc, _, _ in out if tc in skipped]
  for tc, idx in (("A", 0), ("B", 1)):
    if tc in skipped:
      continue
    first = wg[idx] * mt[idx]
    rowBytes = nbytes(du if kContig[tc] else mt[idx])
    chunks = range(0, rowBytes, 256)
    if kContig[tc]:
      need = [r * nbytes(ld[tc]) + nbytes(t * du) + c for r in range(first, min(first + mt[idx], rows[tc])) for t in tiles
              for c in chunks if nbytes(t * du) + c < min(nbytes((t + 1) * du), nbytes(k))]
    else:
      need = [r * nbytes(ld[tc]) + nbytes(first) + c for t in tiles for r in range(t * du, min((t + 1) * du, k))
              for c in chunks if first < sizes[tc] and nbytes(first) + c < min(nbytes(first + mt[idx]), nbytes(sizes[tc]))]
    missing = [x for x in need if (tc, (bounds[tc][0] + x) >> 8) not in got]
    assert not missing, "%s: %u row starts not prefetched, e.g. offset %#x" % (tc, len(missing), missing[0])
  for tc, (mik, mxUnit) in (mx or {}).items():
    idx = 0 if tc == "MXSA" else 1
    size = sizes["A" if tc == "MXSA" else "B"]
    first, pitch, gpt = wg[idx] * mt[idx], size * mxUnit, du // mik
    end = min(first + mt[idx], size) * mxUnit
    need = [x for t in tiles for g in range(t * gpt, min((t + 1) * gpt, -(-k // mik))) if first < size
            for x in range(g * pitch + first * mxUnit, g * pitch + end, 64)]
    missing = [x for x in need if (tc, (bounds[tc][0] + x) >> 8) not in got]
    assert not missing, "%s: %u scale bytes not prefetched, e.g. offset %#x" % (tc, len(missing), missing[0])
  return out


_PLAIN = {"ClusterDim": [2, 1], "ClusterAIDMapping": -1, "StaggerU": 0}


@pytest.mark.parametrize("overrides, kContig, m, n, k, wg, tensors", [
  # TN BF16 at entry, MT128x128x64: rows past M and K-tile 1 at K = DepthU + 1 (the E of a K-contiguous tensor ends
  # one K-tile-1 offset short)
  (_PLAIN, (True, True), 100, 100, 65, (0, 0, 1), {"A", "B"}),
  (_PLAIN, (True, True), 1000, 1000, 255, (7, 3, 0), {"A", "B"}),
  # a tile of A or B that starts past the matrix (cluster padding): the work-group prefetches nothing
  (_PLAIN, (True, True), 100, 100, 65, (1, 0, 1), set()),
  (_PLAIN, (True, True), 100, 100, 65, (0, 1, 0), set()),
  # after the tile setup (the cluster remap)
  (dict(_PLAIN, ClusterAIDMapping=-2), (True, True), 100, 300, 65, (0, 2, 1), {"A", "B"}),
  (dict(_PLAIN, ClusterAIDMapping=-2), (True, True), 100, 300, 65, (1, 2, 1), set()),
  # NN: an M-contiguous A, whose K-tile 1 moves by DepthU rows and is clamped again
  (dict(_PLAIN, LDSTrInst=True, ProblemType={"TransposeA": False}), (False, True), 128, 128, 65, (0, 0, 1), {"A", "B"}),
  (dict(_PLAIN, LDSTrInst=True, ProblemType={"TransposeA": False}), (False, True), 300, 128, 100, (2, 0, 0), {"A", "B"}),
  (dict(_PLAIN, LDSTrInst=True, ProblemType={"TransposeA": False}), (False, True), 100, 128, 65, (51, 0, 1), set()),
  # clusters of 2 x 2 at entry: WorkGroup1 from cluster_y and wg_y
  (dict(_PLAIN, ClusterDim=[2, 2]), (True, True), 300, 300, 100, (1, 1, 1), {"A", "B"}),
  (dict(_PLAIN, ClusterDim=[2, 2]), (True, True), 300, 300, 100, (2, 3, 0), set()),
])
def test_block_prefetches_inside_the_matrices(gfx1250_iim, assembler, overrides, kContig, m, n, k, wg, tensors):
  """Every prefetch of the block lies in A or B of the work-group's batch, and the work-group's rows are prefetched, for
  edge tiles (DepthU 64: K-tile 0 only); a work-group whose tile of A or B starts past the matrix prefetches nothing."""
  _, asm = _emit(gfx1250_iim, assembler, **overrides)
  out = _runBlock(asm, 128, (128, 128), 64, dict(zip("AB", kContig)), 2, m, n, k, 2, wg, tuple(overrides["ClusterDim"]))
  if not tensors:
    assert out is None
    return
  assert {tc for tc, _, _ in out} == tensors
  assert {tile for _, tile, _ in out} == {0}


def test_block_rows_of_two_lines(gfx1250_iim, assembler):
  """K-tile rows of two lines (MT64x64x256 BF16: two lanes a row): K-tile 1's chunks clamped to the row's end (the tile
  of the last row, K = 300), K-tile 1 for a K past 4 * DepthU too (K = 2000), and tiles that start 4 GiB into A (the
  SADDR takes the high half of T; the first row * ld past 2^32 elements)."""
  _, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 2, 2, 2, 2], **dict(_PLAIN, DepthU=256))
  assert "_MT64x64x256_" in _first_name(asm)
  kc = {"A": True, "B": True}
  for m, n, k, wg, ldPad, tensors in ((200, 200, 300, (1, 1, 1), 0, "AB"), (100, 100, 300, (1, 1, 1), 0, "AB"),
                                      (200, 200, 2000, (1, 1, 1), 0, "AB"),  # K > 4 * DepthU: K-tile 1 as well
                                      (700, 100, 100, (8, 0, 0), (1 << 22) - 100, "AB"),
                                      # cluster_x 8: B is prefetched by the first 8 clusters along M
                                      (1100, 100, 100, (16, 0, 0), (1 << 22) + (1 << 21) - 100, "A")):
    out = _runBlock(asm, 128, (64, 64), 256, kc, 2, m, n, k, 2, wg, (2, 1), ldPad=ldPad)
    assert {tc for tc, _, _ in out} == set(tensors)


@pytest.mark.parametrize("variant", [(False, False), (True, True)])
@pytest.mark.parametrize("cluster, m, n", [([4, 1], 100, 600), ([2, 2], 300, 100)])
def test_cluster_padding_prefetches_nothing(gfx1250_iim, assembler, monkeypatch, variant, cluster, m, n):
  """A grid padded to whole clusters: the work-groups whose tile of A or B starts past the matrix prefetch nothing, and
  the work-groups inside it prefetch every line of their tiles (A and B ahead of the guard, or one after the other)."""
  real = GL2EntryPrefetch.entryVariants
  monkeypatch.setattr(GL2EntryPrefetch, "entryVariants", lambda k, l: [v for v in real(k, l) if v[:2] == variant])
  _, asm = _emit(gfx1250_iim, assembler, **dict(_PLAIN, ClusterDim=cluster))
  assert "(Entry) */" in asm
  kc = {"A": True, "B": True}
  nwg = [-(-(-(-size // 128)) // c) * c for size, c in ((m, cluster[0]), (n, cluster[1]))]
  for wg0 in range(nwg[0]):
    for wg1 in range(nwg[1]):
      out = _runBlock(asm, 128, (128, 128), 64, kc, 2, m, n, 100, 2, (wg0, wg1, 1), tuple(cluster))
      assert (out is None) == (wg0 * 128 >= m or wg1 * 128 >= n), (wg0, wg1)


@pytest.mark.parametrize("variant", [(False, False), (True, False), (True, True)])
def test_entry_variants_prefetch_the_same(gfx1250_iim, assembler, monkeypatch, variant):
  """Each ENTRY variant (entryVariants: K-tile 1's addresses apart or in place, A and B ahead of the guard or one after
  the other with one SADDR pair) prefetches inside the matrices and the work-group's lines (MT64x64x256 BF16, two lanes
  a row)."""
  real = GL2EntryPrefetch.entryVariants
  monkeypatch.setattr(GL2EntryPrefetch, "entryVariants", lambda k, l: [v for v in real(k, l) if v[:2] == variant])
  _, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 2, 2, 2, 2], **dict(_PLAIN, DepthU=256))
  assert "(Entry) */" in asm
  saddrs = {m.group(1) for m in re.finditer(r"_prefetch_b8 v\d+, (s\[\d+:\d+\]).*// K-tile \d of [AB]$", asm, re.M)}
  assert len(saddrs) == (1 if variant[1] else 2)
  assert bool(re.search(r"^v_add_(nc_)?u32 .*// K-tile 1 chunk$", asm, re.M)) == variant[0]
  for m, n, k, wg in ((200, 200, 300, (1, 1, 1)), (100, 100, 300, (1, 1, 1)), (100, 100, 100, (1, 1, 0))):
    out = _runBlock(asm, 128, (64, 64), 256, {"A": True, "B": True}, 2, m, n, k, 2, wg, (2, 1))
    assert {tc for tc, _, _ in out} == {"A", "B"}


def test_entry_in_place_when_the_c_vgprs_are_short(gfx1250_iim, assembler):
  """MT32x16x512 on 64 threads: 8 C VGPRs, fewer than K-tile 1's own addresses take; K-tile 1 moves K-tile 0's
  addresses in place, still at entry."""
  _, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 1, 1, 2, 1], **dict(_PLAIN, DepthU=512, ClusterDim=[4, 1]))
  assert "_MT32x16x512_" in _first_name(asm) and "(Entry) */" in asm
  assert re.search(r"^v_add_(nc_)?u32 .*// K-tile 1 chunk$", asm, re.M)
  for m, n, k, wg in ((100, 100, 700, (1, 2, 0)), (40, 30, 520, (1, 1, 0))):
    out = _runBlock(asm, 64, (32, 16), 512, {"A": True, "B": True}, 2, m, n, k, 1, wg, (4, 1))
    assert {tile for _, tile, _ in out} == {0, 1}


def test_block_m_contiguous_after_a_clamped_k_contiguous(gfx1250_iim, assembler):
  """Alik_Bjlk MT32x256x256 BF16: A's rows and B's MacroTile segments both take two lanes. A clamps its chunks to the row's
  end in place; B starts from the lane layout again (K = 100: B's second line of every K row is prefetched)."""
  _, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 1, 8, 2, 2],
                 **dict(_PLAIN, DepthU=256, LDSTrInst=True, ProblemType={"TransposeB": True}))
  assert "_MT32x256x256_" in _first_name(asm)
  out = _runBlock(asm, 128, (32, 256), 256, {"A": True, "B": False}, 2, 100, 600, 100, 2, (1, 1, 1), (2, 1))
  assert {tc for tc, _, _ in out} == {"A", "B"}


@pytest.mark.parametrize("overrides, tile1", [
  (dict(_PLAIN), False),                                       # DepthU 64: K-tile 1 in K-tile 0's lines
  (dict(_PLAIN, DepthU=128), True),                            # MT128x128x128: 2^21
  (dict(_PLAIN, DepthU=128, mi=[16, 16, 32, 1, 1, 8, 4, 2, 2]), False),  # MT256x128x128: MacroTile0 256
  (dict(_PLAIN, DepthU=256, mi=[16, 16, 32, 1, 1, 4, 5, 2, 2]), False),  # MT128x160x256: 5 * 2^20
])
def test_k_tile_1_decided_when_generated(gfx1250_iim, assembler, overrides, tile1):
  """K-tile 1 only for MacroTile0 <= 128, a K-tile of at most SECOND_KTILE_MAX_WORK and a DepthU of a line (numTiles):
  the other kernels have no K-tile 1 code, and no kernel tests at runtime whether K-tile 1 is in K-tile 0's lines."""
  _, asm = _emit(gfx1250_iim, assembler, **overrides)
  assert bool(_prefetches(asm, "A", 1)) == tile1 and ("K-tile 1" in asm) == tile1
  assert "PGLE_SkipK1" not in asm and "K-tile 1 in K-tile 0's lines" not in asm


def test_block_forced_on_rows_past_2_31(gfx1250_iim, assembler):
  """PrefetchGL2Entry=1 has no tile bound: an A of more than 2^31 rows keeps the lanes' rows (v_min_i32 takes the rows
  left signed)."""
  _, asm = _emit(gfx1250_iim, assembler, **_PLAIN)
  out = _runBlock(asm, 128, (128, 128), 64, {"A": True, "B": True}, 2, (1 << 31) + (1 << 23) + 100, 300, 65, 1,
                  (0, 0, 0), (2, 1), ldPad=63)
  assert {tc for tc, _, _ in out} == {"A", "B"}


def test_block_m_contiguous_rows_of_2_31_bytes_or_more(gfx1250_iim, assembler):
  """NN BF16, K = 1, M = 1,100,000,000: A is one row of K of 2.2 GB, its E short (extent). The last work-group's tile
  starts past that E: it skips A, no lane past A's end (and B, its cluster_x past the first 8). The first work-group
  (T = 0) prefetches inside A."""
  _, asm = _emit(gfx1250_iim, assembler, **dict(_PLAIN, LDSTrInst=True, ProblemType={"TransposeA": False}))
  m, kc = 1100000000, {"A": False, "B": True}
  assert _runBlock(asm, 128, (128, 128), 64, kc, 2, m, 100, 1, 1, (-(-m // 128) - 1, 0, 0), (2, 1),
                   skipped=("A",)) is None
  out = _runBlock(asm, 128, (128, 128), 64, kc, 2, m, 100, 1, 1, (0, 0, 0), (2, 1))
  assert {tc for tc, _, _ in out} == {"A", "B"}


def test_block_left_out_when_its_sgprs_do_not_fit():
  """After the LDS no-op atomic or the tile setup the block allocates GL2EntryPrefetch.NUM_SGPRS SGPRs: a kernel where
  they do not fit under MaxSgpr is generated without it."""
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly
  asked = []
  writer = SimpleNamespace(tmpSgprFits=lambda num, align: asked.append((num, align)) or False)
  module = KernelWriterAssembly.gl2EntryPrefetch(writer, {}, AFTER_TILE)
  assert asked == [(GL2EntryPrefetch.NUM_SGPRS, 2)] and "too few SGPRs" in module.name


def test_hoisted_takes_one_element_size():
  """A and B go ahead of the guard only when both are K-contiguous and of one element size; else one after the other,
  each with its own lane layout and chunk limits (one SADDR pair at entry)."""
  kernel = _planKernel(256, mt=(64, 64))
  assert GL2EntryPrefetch._hoisted(kernel, LINE, False) and not GL2EntryPrefetch._hoisted(kernel, LINE, True)
  mixed = dict(kernel, ProblemType=dict(kernel["ProblemType"], DataTypeB=DataType("f8")))
  assert not GL2EntryPrefetch._hoisted(mixed, LINE, False) and GL2EntryPrefetch.entryPairSgprs(mixed, LINE, False) == 2


def test_block_skips_lane_offsets_past_2_31(gfx1250_iim, assembler):
  """MT256x128x64: A's lanes reach 256 rows; an ld of 2^22 BF16 or more (255 rows * ld bytes >= 2^31, past the signed
  VGPR offset) skips the block."""
  _, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 8, 4, 2, 2], **_PLAIN)
  assert "_MT256x128x64_" in _first_name(asm)
  kc = {"A": True, "B": True}
  assert _runBlock(asm, 128, (256, 128), 64, kc, 2, 300, 300, 100, 1, (0, 0, 0), (2, 1), ldPad=(1 << 22) - 164)
  assert _runBlock(asm, 128, (256, 128), 64, kc, 2, 300, 300, 100, 1, (0, 0, 0), (2, 1), ldPad=3 << 21) is None


def test_entry_borrows_idle_c_vgprs(gfx1250_iim, assembler):
  """At entry the block writes only C VGPRs (idle until the first MFMA): [vgprValuC, + MacroTile0 * MacroTile1 /
  NumThreads)."""
  _, asm = _emit(gfx1250_iim, assembler, **_PLAIN)
  block = _Block(asm, 128)
  c0, x, dsts = block.syms["vgprValuC"], block.msb & 0xff, set()
  for line in block.lines[block.start:block.done]:
    mn, _, rest = line.partition(" ")
    if mn == "s_set_vgpr_msb":
      x = int(rest, 0) & 0xff
    elif mn.startswith("v_"):
      dsts.add(block._vidx(rest.split(",")[0].strip(), (x >> 6) & 3))
  assert dsts and all(c0 <= d < c0 + 128 * 128 // 128 for d in dsts), sorted(dsts)


@pytest.mark.parametrize("k, wg", [(128, (0, 0, 1)), (100, (1, 0, 0)), (300, (0, 1, 1)), (256, (1, 1, 0))])
def test_mx_block_prefetches_inside_the_scales(gfx1250_iim, assembler, k, wg):
  """MXF4 TN: every prefetch lies in A, B or the scales of the work-group's batch, also for a K-tile with fewer K
  groups than DepthU / MatrixInstK (its last groups are clamped to the scales' end)."""
  _, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 128, 1, 1, 4, 4, 2, 2], ClusterDim=[2, 1], ClusterAIDMapping=-1,
                 **_MXF4)
  assert "_MT128x128x256_" in _first_name(asm)
  out = _runBlock(asm, 128, (128, 128), 256, {"A": True, "B": True}, 0.5, 200, 200, k, 2, wg, (2, 1),
                  mx={"MXSA": (128, 4), "MXSB": (128, 4)})
  assert {tc for tc, _, _ in out} == {"A", "B", "MXSA", "MXSB"}


def test_mx_block_odd_lda_skips_a_only(gfx1250_iim, assembler):
  """MXF4 TN with an odd ldA (A's rows start inside a byte): the block skips A and prefetches B and the scales inside
  their matrices (the batch is computed ahead of A's section, which the skip leaves)."""
  _, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 128, 1, 1, 4, 4, 2, 2], ClusterDim=[2, 1], ClusterAIDMapping=-1,
                 **_MXF4)
  out = _runBlock(asm, 128, (128, 128), 256, {"A": True, "B": True}, 0.5, 200, 200, 300, 2, (0, 1, 1), (2, 1),
                  mx={"MXSA": (128, 4), "MXSB": (128, 4)}, ldPad=1, ldPadB=0, skipped=("A",))
  assert {tc for tc, _, _ in out} == {"B", "MXSA", "MXSB"}


@pytest.mark.parametrize("caidm", [-1, -2])
def test_block_skips_k_0(gfx1250_iim, assembler, caidm):
  """K == 0 (the host may pass null A and B) and an ArgType other than 0 prefetch nothing; K == 1 does. At entry the
  block leaves the cluster_id SGPR alone."""
  _, asm = _emit(gfx1250_iim, assembler, **dict(_PLAIN, ClusterAIDMapping=caidm))
  kc, cluster = {"A": True, "B": True}, [2, 1]
  assert _runBlock(asm, 128, (128, 128), 64, kc, 2, 100, 100, 0, 1, (0, 0, 0), tuple(cluster)) is None
  assert _runBlock(asm, 128, (128, 128), 64, kc, 2, 100, 100, 65, 1, (0, 0, 0), tuple(cluster), argType=1) is None
  assert _runBlock(asm, 128, (128, 128), 64, kc, 2, 100, 100, 1, 1, (0, 0, 0), tuple(cluster))
  block = _Block(asm, 128)
  getreg = [re.match(r"^s_getreg_b32 (s\d+), ", l) for l in block.lines[:block.start] if l.startswith("s_getreg_b32 ")]
  if caidm == -1:
    cid = int(getreg[-1].group(1)[1:])
    for line in block.lines[block.start:block.done]:
      dst = line.partition(" ")[2].split(",")[0].strip() if line.startswith("s_") else ""
      m = re.match(r"^s(\d+)$", dst) or re.match(r"^s\[(\d+):(\d+)\]$", dst)
      if m:
        assert cid not in range(int(m.group(1)), int(m.groups()[-1]) + 1), line



_MX_SCALES = {"MXSA": (128, 4), "MXSB": (128, 4)}


@pytest.mark.parametrize("overrides, entry, kContig, mx", [
  (_AUTO_ENTRY, True, "AB", None),
  (dict(_AUTO_ENTRY, ClusterAIDMapping=-2), False, "AB", None),
  (dict(_AUTO_ENTRY, ClusterDim=[3, 1], ForceDisableShadowInit=True), False, "AB", None),
  # PrefetchGL2Entry=1 (auto takes TN BF16 only): NN at entry, NT in clusters along N, TT in clusters of 2 x 2 (DepthU
  # 256: rows of A of two lanes), MXF4 TN with its scales
  (dict(_PLAIN, LDSTrInst=True, ProblemType={"TransposeA": False, "TransposeB": False}), True, "B", None),
  (dict(_PLAIN, ClusterDim=[1, 2], LDSTrInst=True, ProblemType={"TransposeA": False, "TransposeB": True}), True, "",
   None),
  (dict(_PLAIN, ClusterDim=[2, 2], DepthU=256, LDSTrInst=True, ProblemType={"TransposeA": True, "TransposeB": True}),
   True, "A", None),
  (dict(_PLAIN, mi=[16, 16, 128, 1, 1, 4, 4, 2, 2], **_MXF4), True, "AB", _MX_SCALES),
])
def test_prefetchers_cover_every_line(gfx1250_iim, assembler, overrides, entry, kContig, mx):
  """At entry and later (after the tile setup for the cluster remap, and for ForceDisableShadowInit with a ClusterDim
  that is not a power of two: the clusters of the work-group ids are found without a division), for each transpose and
  for the MX scales: a work-group prefetches A only when its
  cluster_y is below PREFETCH_OWNER_CLUSTERS, B only when its cluster_x is, and the scales when it prefetches A or B;
  one that prefetches neither and a padded one (its tile of A or B starts past the matrix) prefetch nothing; together
  the work-groups prefetch every line of every tile of each batch (_runBlock checks the lines of the tensors a
  work-group prefetches)."""
  _, asm = _emit(gfx1250_iim, assembler, **overrides)
  assert "_PGLE1_" in _first_name(asm) and "_MT128x128x" in _first_name(asm)
  assert ("label_PGLE_Begin_" in asm) != entry
  n_ = GL2EntryPrefetch.PREFETCH_OWNER_CLUSTERS
  assert n_ == 8
  cd = tuple(overrides["ClusterDim"])
  du, bpe = overrides.get("DepthU", 64), 0.5 if mx else 2
  k = 300 if du == 256 else 100
  # 9 clusters along M (the last work-group padded), 9 along N, 2 batches
  m, n, batches = (9 * cd[0] - 1) * 128 - 50, 9 * cd[1] * 128, 2
  tilesM, tilesN = -(-m // 128), -(-n // 128)
  nwg = (-(-tilesM // cd[0]) * cd[0], -(-tilesN // cd[1]) * cd[1])
  got = {}
  for b in range(batches):
    for wg0 in range(nwg[0]):
      for wg1 in range(nwg[1]):
        pa, pb = wg1 // cd[1] < n_, wg0 // cd[0] < n_
        padded = wg0 >= tilesM or wg1 >= tilesN
        out = _runBlock(asm, 128, (128, 128), du, {tc: tc in kContig for tc in "AB"}, bpe, m, n, k, batches,
                        (wg0, wg1, b), cd, mx=mx)
        if padded or not (pa or pb):
          assert out is None, (wg0, wg1, b)
          continue
        tensors = {tc for tc, p in (("A", pa), ("B", pb)) if p} | set(mx or ())
        assert out is not None and {tc for tc, _, _ in out} == tensors, (wg0, wg1, b)
        # _runBlock checked that the work-group prefetched every line of its tiles of the tensors it prefetches
        for tc in tensors:
          got.setdefault((tc, b), set()).add(wg0 if tc in ("A", "MXSA") else wg1)
  # each tile of A and B (and of their scales) of each batch, so each of their lines, has a prefetcher
  for b in range(batches):
    for tc in ("A", "B") + tuple(mx or ()):
      assert got[(tc, b)] == set(range(tilesM if tc in ("A", "MXSA") else tilesN)), (tc, b)
