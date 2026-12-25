# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for PrefetchGL2Write (Components/GL2WritePrefetch.py): the reject reasons and the auto rule, where the
decision and the touches go (ENTRY behind an in-line test, the decide behind the prologue's last tensor load, the hooks of
the unroll loop with and without a no-load loop, wave 0 alone in a cluster barrier's wave-split loop) and the lines they
touch, emulated on the emitted code against the rule. CPU only."""

import random
import re

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Components import GL2WritePrefetch

from emit_test_helpers import emit_asm
from toolchain_test_helpers import copy_isa_info_map

pytestmark = pytest.mark.unit

LINE = 256
M32, M64 = (1 << 32) - 1, (1 << 64) - 1


def _rejectState(isa=(12, 5, 0), **overrides):
  pt = {"IndexAssignmentsA": [3, 0, 2], "IndexAssignmentsB": [3, 1, 2], "UseInitialStridesCD": False,
        "DestDataType": DataType("b"), "Batched": True, "StridedBatched": True, "GroupedGemm": False,
        "SupportUserArgs": True, "Sparse": 0, "FusedA2A": "Disabled", "DataTypeA": DataType("b"),
        "DataTypeB": DataType("b"), "MXBlockA": 0, "MXBlockB": 0}
  state = {"WavefrontSize": 32, "enableTDMA": True, "enableTDMB": True, "TileProcessingStrategy": "None",
           "GlobalSplitU": 1, "UseSubtileImpl": False, "UseLoopModel": False, "UseCustomMainLoopSchedule": 0,
           "PrefetchGlobalRead": 2, "UnrollLoopSwapGlobalReadOrder": 0, "DirectToVgprA": False,
           "DirectToVgprB": False, "AdaptiveGemmNTAB": 0, "MacroTile0": 128, "MacroTile1": 128, "NumThreads": 128,
           "ClusterDim": [2, 1], "SuppressNoLoadLoop": False, "ProblemType": pt}
  for key, value in overrides.items():
    (pt if key in pt else state)[key] = value
  return isa, state


@pytest.mark.parametrize("isa, overrides, reason", [
  ((12, 5, 0), {}, None),
  ((12, 5, 1), {}, "requires gfx1250"),
  # no benefit there now: rejected, and off in auto mode
  ((12, 5, 0), {"ClusterDim": [1, 1]}, "requires clusters"),
  ((12, 5, 0), {"TileProcessingStrategy": "DataParallel"}, "persistent"),
  ((12, 5, 0), {"TileProcessingStrategy": "StreamK"}, "persistent"),
  ((12, 5, 0), {"GlobalSplitU": 2}, "compile-time GlobalSplitU > 1"),
  ((12, 5, 0), {"WavefrontSize": 64}, "wave32"),
  ((12, 5, 0), {"enableTDMB": False}, "tensor loads of A and B"),
  ((12, 5, 0), {"IndexAssignmentsA": [0, 3, 2]}, "Alik_Bljk"),
  ((12, 5, 0), {"UseInitialStridesCD": True}, "contiguous columns"),
  ((12, 5, 0), {"DestDataType": DataType("z")}, "1, 2, 4 or 8 bytes"),
  ((12, 5, 0), {"StridedBatched": False}, "pointer array"),
  ((12, 5, 0), {"GroupedGemm": True}, "GroupedGemm"),
  ((12, 5, 0), {"SupportUserArgs": False}, "SupportUserArgs"),
  ((12, 5, 0), {"Sparse": 1}, "Sparse"),
  ((12, 5, 0), {"FusedA2A": "A2AGemm"}, "FusedA2A"),
  ((12, 5, 0), {"UseSubtileImpl": True}, "default unroll loop"),
  ((12, 5, 0), {"UseLoopModel": True}, "default unroll loop"),
  ((12, 5, 0), {"PrefetchGlobalRead": 0}, "PrefetchGlobalRead 1 or 2"),
  ((12, 5, 0), {"PrefetchGlobalRead": 3}, "PrefetchGlobalRead 1 or 2"),
  ((12, 5, 0), {"DirectToVgprA": True}, "one unroll loop"),
  # no bound on the tile, no HalfPLR left out
  ((12, 5, 0), {"MacroTile0": 512, "MacroTile1": 1024}, None),
  ((12, 5, 0), {"MacroTile0": 16, "ClusterDim": [8, 1]}, None),
  ((12, 5, 0), {"HalfPLR": 3, "SuppressNoLoadLoop": True}, None),
  # the work-groups that share a 256 B line of D must be in one cluster
  ((12, 5, 0), {"MacroTile0": 64}, None),
  ((12, 5, 0), {"MacroTile0": 64, "ClusterDim": [1, 4]}, "in one cluster"),
  ((12, 5, 0), {"MacroTile0": 192, "ClusterDim": [1, 2]}, "in one cluster"),
  ((12, 5, 0), {"MacroTile0": 192, "ClusterDim": [4, 1]}, None),
  ((12, 5, 0), {"MacroTile0": 128, "DestDataType": DataType("f8"), "ClusterDim": [1, 2]}, "in one cluster"),
  ((12, 5, 0), {"MacroTile0": 128, "DestDataType": DataType("f8"), "ClusterDim": [2, 2]}, None),
  ((12, 5, 0), {"MacroTile0": 32, "DestDataType": DataType("s"), "ClusterDim": [2, 1]}, None),
  # D stores with a cache hint: a non-temporal store to a touched line is slow (TemporalHintD 1 measured)
  ((12, 5, 0), {"TemporalHintD": 1}, "without cache hints"),
  ((12, 5, 0), {"TemporalHintD": 3}, "without cache hints"),
  ((12, 5, 0), {"NonTemporalD": 4}, "without cache hints"),
  ((12, 5, 0), {"NonTemporalD": 1}, "without cache hints"),
])
def test_reject_reason(isa, overrides, reason):
  isa, state = _rejectState(isa, **overrides)
  got = GL2WritePrefetch.rejectReason(state, isa)
  assert got is None if reason is None else reason in got


# --- emitted kernels -------------------------------------------------------------------------------------------

def _params(gfx1250_iim, **overrides):
  """A bf16 TN gfx1250 kernel with tensor loads of A and B, PrefetchGL2Write=1, PGR2, DepthU 64, MT 128x128, clusters of
  2 x 1 with the cluster remap (ClusterAIDMapping -2: the work-group ids are not final at entry, so no ENTRY block)."""
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

  isa = gfxToIsa("gfx1250")
  mi = overrides.pop("mi", [16, 16, 32, 1, 1, 4, 4, 2, 2])
  problemType = {
    "OperationType": "GEMM", "DataType": "B", "MacDataTypeA": "B", "MacDataTypeB": "B",
    "DestDataType": "B", "ComputeDataType": "s", "HighPrecisionAccumulate": True,
    "TransposeA": True, "TransposeB": False, "UseBeta": True, "Batched": True,
    "MXBlockA": 0, "MXBlockB": 0,
  }
  params = {
    "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
    "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 64,
    "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
    "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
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
    "TDMFuse": 0, "TDMSplit": False, "InitCIterWmma": 0, "PrefetchGL2Entry": 0, "PrefetchGL2Write": 1,
    "ClusterDim": [2, 1], "ClusterAIDMapping": -2, "SuppressNoLoadLoop": False,
  }
  problemType.update(overrides.pop("ProblemType", {}))
  params.update(overrides)
  params.update(matrixInstructionToMIParameters(
    mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"], gfx1250_iim))
  return params


def _emit(gfx1250_iim, assembler, **overrides):
  sol, asm = emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, **overrides))
  assert asm, "rejected: %s" % sol.get("RejectReason", "?")
  return [line.split("//")[0].strip() for line in asm.splitlines()], asm


def _first(lines, pattern, start=0):
  return next(i for i in range(start, len(lines)) if re.search(pattern, lines[i]))


def _atomics(lines):
  return [i for i, line in enumerate(lines) if line.startswith("global_atomic_add_u32 ")]


def _name(asm):
  return re.search(r"^\.amdhsa_kernel (\S+)", asm, re.M).group(1)


# The work-group ids are final at entry: ENTRY touches K <= DepthU.
_ENTRY = {"ClusterDim": [2, 1], "ClusterAIDMapping": -1}
# HalfPLR (SuppressNoLoadLoop, three copies of the unroll loop) without the wave-split loop of a cluster barrier.
_ONE_LOOP = {"HalfPLR": 1, "InitCIterWmma": 1}


def test_off_emits_nothing(gfx1250_iim, assembler):
  """PrefetchGL2Write=0 emits no touch and leaves the name alone; on, the name carries PGLW1."""
  lines, asm = _emit(gfx1250_iim, assembler, PrefetchGL2Write=0, **_ENTRY)
  assert not _atomics(lines) and "PGLW_" not in asm and "PrefetchGL2Write" not in asm and "PGLW" not in _name(asm)
  lines, asm = _emit(gfx1250_iim, assembler, **_ENTRY)
  assert _atomics(lines) and "_PGLW1_" in _name(asm)


@pytest.mark.parametrize("overrides, mtypeNC, on", [
  ({}, False, True), ({"ClusterDim": [1, 2]}, False, True), ({"MacroTile0": 64}, False, True),
  ({"ClusterDim": [1, 1]}, False, False), ({"GlobalSplitU": 2}, False, False),
  ({"TileProcessingStrategy": "DataParallel"}, False, False), ({"UseSubtileImpl": True}, False, False),
  ({"FusedA2A": "GemmA2A"}, False, False), ({"ClusterDim": [1, 2], "MacroTile0": 64}, False, False),
  ({"TemporalHintD": 1}, False, False), ({"NonTemporalD": 4}, False, False),   # D stores with a cache hint
  ({"DataTypeA": DataType("h"), "DataTypeB": DataType("h")}, False, False),   # not measured
  ({"DataTypeA": DataType("F4"), "DataTypeB": DataType("F4"), "MXBlockA": 32, "MXBlockB": 32}, False, False),
  ({"HalfPLR": 1}, False, True), ({"HalfPLR": 2}, False, True), ({"HalfPLR": 3}, False, False),
  ({}, True, False),                                 # gfx1250-strict: memory that may be mapped non-coherent
])
def test_auto_rule(overrides, mtypeNC, on):
  """PrefetchGL2Write=-1 takes a kernel of a measured problem type (TN BF16) that supports the touches, of any tile and of
  HalfPLR 0 to 2, unless the target may map memory non-coherent; every other kernel is off, not rejected."""
  isa, state = _rejectState(**overrides)
  assert GL2WritePrefetch.autoRule(state, isa, mtypeNC) is on


def test_auto_takes_a_type_once_listed(monkeypatch):
  """A problem type joins auto mode by its GL2EntryPrefetch.autoKind in AUTO_KINDS (MXF4 TN here)."""
  isa, state = _rejectState(DataTypeA=DataType("F4"), DataTypeB=DataType("F4"), MXBlockA=32, MXBlockB=32)
  assert not GL2WritePrefetch.autoRule(state, isa, False)
  monkeypatch.setattr(GL2WritePrefetch, "AUTO_KINDS", GL2WritePrefetch.AUTO_KINDS + ("mxf4",))
  assert GL2WritePrefetch.autoRule(state, isa, False)


@pytest.mark.parametrize("value, overrides, mtypeNC, expected, rejected", [
  (-1, {}, False, 1, False), (0, {}, False, 0, False), (1, {}, False, 1, False),
  (2, {}, False, 2, True),                           # no other value
  (-1, {"ClusterDim": [1, 1]}, False, 0, False), (1, {"ClusterDim": [1, 1]}, False, 1, True),
  (-1, {"GlobalSplitU": 2}, False, 0, False), (1, {"GlobalSplitU": 2}, False, 1, True),
  (-1, {"TileProcessingStrategy": "StreamK"}, False, 0, False), (1, {"TileProcessingStrategy": "StreamK"}, False, 1, True),
  (-1, {"TemporalHintD": 1}, False, 0, False), (1, {"TemporalHintD": 1}, False, 1, True),
  (-1, {"NonTemporalD": 2}, False, 0, False), (1, {"NonTemporalD": 2}, False, 1, True),
  (-1, {}, True, 0, False), (1, {}, True, 1, False),   # gfx1250-strict: auto off, 1 stays on
])
def test_resolve(value, overrides, mtypeNC, expected, rejected):
  """-1 is an input only: resolve() turns it into 1 where the auto rule takes the kernel, else into 0; 1 stays, with the
  reason it cannot be generated; other values are rejected."""
  isa, state = _rejectState(**dict(overrides, PrefetchGL2Write=value))
  reason = GL2WritePrefetch.resolve(state, isa, mtypeNC)
  assert state["PrefetchGL2Write"] == expected and (reason is not None) == rejected


def test_auto_is_on_where_supported_and_off_elsewhere(gfx1250_iim, assembler, capsys):
  """PrefetchGL2Write=-1 resolves into 1 on a supported cluster kernel, at entry and after the prologue: the code and the
  name of 1; without clusters, and where 1 is rejected, into 0: the kernel of 0."""
  for overrides in (_ENTRY, {}):
    lines1, asm1 = _emit(gfx1250_iim, assembler, **overrides)
    assert _atomics(lines1) and _emit(gfx1250_iim, assembler, PrefetchGL2Write=-1, **overrides)[1] == asm1
  # no clusters; MacroTile0 64 in clusters of 1 x 2: two clusters share a 256 B line of D
  for overrides, reason in (({"ClusterDim": [1, 1]}, "requires clusters"),
                            ({"mi": [16, 16, 32, 1, 1, 2, 4, 2, 2], "ClusterDim": [1, 2]}, "in one cluster")):
    capsys.readouterr()
    sol, asm = emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, **overrides))
    assert not asm and not sol.get("Valid") and reason in capsys.readouterr().out
    lines0, asm0 = _emit(gfx1250_iim, assembler, PrefetchGL2Write=0, **overrides)
    assert not _atomics(lines0) and _emit(gfx1250_iim, assembler, PrefetchGL2Write=-1, **overrides)[1] == asm0


def test_auto_off_on_gfx1250_strict(gfx1250_iim, assembler):
  """gfx1250-strict shares gfx1250's ISA and may map memory non-coherent (its MTypeNC capability): auto resolves
  PrefetchGL2Write into 0 there, 1 stays on. PrefetchGL2Entry is on by auto on both."""
  from tensilelite.Common.Capabilities import applyArchCapOverrides
  from tensilelite.SolutionStructs.Solution import Solution
  strict = copy_isa_info_map(gfx1250_iim)
  applyArchCapOverrides(strict, ["gfx1250-strict"])
  for iim, auto in ((gfx1250_iim, 1), (strict, 0)):
    for value, expected in ((-1, auto), (1, 1), (0, 0)):
      sol = Solution(_params(iim, **dict(_ENTRY, PrefetchGL2Write=value, PrefetchGL2Entry=-1)), False, True, False,
                     assembler, iim)
      assert sol["Valid"] and (sol["PrefetchGL2Write"], sol["PrefetchGL2Entry"]) == (expected, 1), (value, auto)


def _entryTest(lines):
  """(getreg, branch): the cluster_id s_getreg and the branch of the in-line ENTRY test behind it."""
  getreg = _first(lines, r"^s_getreg_b32 (s\d+), hwreg\((HW_REG_IB_STS2|28), ?6, ?4\)")
  return getreg, _first(lines, r"^s_cbranch_scc0 label_PGLW_Entry(_\d+)?$", getreg)


def _runEntry(wave, lines):
  """A wave runs the in-line ENTRY test and, when it branches there, the block (which returns behind the branch)."""
  getreg, branch = _entryTest(lines)
  go = wave.run(lines, getreg + 1, branch + 1)
  if go and not go.startswith("label_PGLW_EntryDone"):
    assert wave.run(lines, *_block(lines, go)).startswith("label_PGLW_EntryDone")


def test_entry_branch_and_block(gfx1250_iim, assembler):
  """Right after the cluster_id s_getreg an in-line test of a few SALU instructions lets only the waves that can touch
  branch to a block behind the remap's branch for a launch without clusters, which returns right behind the branch; its
  only other branch is the first one, of a launch that touches nothing. The block skips a launch without clusters and
  clusters of another shape (its ids assume ClusterDim)."""
  lines, asm = _emit(gfx1250_iim, assembler, **_ENTRY)
  getreg, branch = _entryTest(lines)
  cid = re.match(r"^s_getreg_b32 (s\d+),", lines[getreg]).group(1)
  test = [l for l in lines[getreg + 1:branch] if l]
  assert re.match(r"^s_and_b32 s\d+, s\[sgprSizesFree\+0\], 126$", test[0])
  assert re.match(r"^s_cbranch_scc0 label_PGLW_EntryDone\w*$", test[1]) and test[1].split()[1] + ":" == lines[branch + 1]
  test = test[2:]
  assert test[0] == "s_cmp_gt_u32 s[sgprSizesSum+0], 64" and len(test) <= 16, test
  assert all(re.match(r"^s_(?!c?branch|cbranch|load|wait|getreg|setreg|sendmsg)\w+ ", l) for l in test), test
  ret = lines[branch + 1]
  assert re.match(r"^label_PGLW_EntryDone\w*:$", ret)
  block = _first(lines, r"^%s:$" % lines[branch].split()[1])
  remapDone = _first(lines, r"^s_branch label_RemapWorkGroupDone$", getreg)
  assert remapDone < block and not [l for l in lines[remapDone + 1:block] if l and not l.startswith("/*")]
  back = _first(lines, r"^s_branch label_PGLW_EntryDone\w*$", block)
  assert lines[back].split()[1] + ":" == ret and lines[back + 1] == "label_EnableCluster:"
  body = lines[block:back]
  noCluster = body.index("s_cmp_eq_u32 %s, 0" % cid)
  assert re.match(r"^s_cbranch_scc1 label_PGLW_EntryDone\w*$", body[noCluster + 1])
  shape = next(i for i, l in enumerate(body) if re.match(r"^s_bfe_u32 (s\d+), ttmp6, 0xc000c$", l))
  assert re.match(r"^s_cmp_lg_u32 s\d+, 0x1$", body[shape + 1])
  assert noCluster < shape < min(i for i, l in enumerate(body) if l.startswith("global_atomic_add_u32"))
  assert len(_atomics(body)) == 1 and "scope:SCOPE_SE" in body[_atomics(body)[0]]


def _blockSpace(lines):
  """[start, stop) of the touch blocks: behind the decide's branch over them."""
  over = _first(lines, r"^s_branch (label_PGLW_BlocksEnd\w*)$")
  label = lines[over].split()[1]
  return over + 1, _first(lines, r"^%s:$" % label, over)


def _noLoopHeadButTheHead(lines):
  """Every label in the unroll loop but its head is reached from above only: StinkyTofu takes a label that a later
  branch targets for the head of a loop."""
  head = _first(lines, r"^label_LoopBeginL:$")
  end = _first(lines, r"^label_LoopEndL:$", head)
  for i in range(head + 1, end):
    if re.match(r"^\w+:$", lines[i]):
      later = [j for j in range(i + 1, len(lines)) if re.match(r"^s_c?branch\w* %s$" % lines[i][:-1], lines[j])]
      assert not later, (lines[i], later)


def test_suppress_no_load_loop_hooks_behind_every_exit_test(gfx1250_iim, assembler):
  """SuppressNoLoadLoop=1 (HalfPLR, three copies of the unroll loop): every copy compares its decremented counter
  with the trigger right behind its exit test; the touch blocks sit ahead of the loop, behind the decide's branch
  over them, and branch back."""
  lines, asm = _emit(gfx1250_iim, assembler, **_ONE_LOOP)
  assert "_SNLL1_" in _name(asm)
  head = _first(lines, r"^label_LoopBeginL:$")
  exits = [i for i, l in enumerate(lines) if re.match(r"^s_cbranch_scc1 label_LoopEndL\w*$", l) and i > head]
  assert len(exits) == 3
  start, stop = _blockSpace(lines)
  assert _first(lines, r"^label_PGLW_Decided\w*:$") < start and stop < head
  for i in exits:
    trig = re.match(r"^s_cmp_eq_u32 s\[sgprLoopCounterL\], (s\d+)$", lines[i + 1])
    assert trig, lines[i + 1]
    go = re.match(r"^s_cbranch_scc1 (label_PGLW_Touch(?:_\d+)?)$", lines[i + 2]).group(1)
    block = _first(lines, r"^%s:$" % go)
    assert start <= block < stop
    back = _first(lines, r"^s_branch label_PGLW_Touched(_\d+)?$", block)
    assert back < stop and lines[i + 3] == lines[back].split()[1] + ":"
    assert _atomics(lines[block:back])
  _noLoopHeadButTheHead(lines)


def _decides(lines):
  """{"PGR2": [start, stop), "one K-tile": [start, stop)}: the prologue's path that loads the second K-tile (from its
  branch to label_skipPGR2_1 to its branch to label_skipPGR2_2) and its path of one K-tile (between the labels)."""
  branch = _first(lines, r"^s_cbranch_scc1 label_skipPGR2_1$")
  join = _first(lines, r"^s_branch label_skipPGR2_2$", branch)
  one = _first(lines, r"^label_skipPGR2_1:$", join)
  return {"PGR2": (branch + 1, join), "one K-tile": (one + 1, _first(lines, r"^label_skipPGR2_2:$", one))}


def _init(asm):
  """The line of SuppressNoLoadLoop's trigger -1 ahead of the prologue's branch for one K-tile."""
  raw = asm.splitlines()
  i = next(i for i, l in enumerate(raw) if l.rstrip().endswith("// PrefetchGL2Write: no touch"))
  assert re.match(r"^s_mov_b32 s\d+, -1 ", raw[i]) and i < _first(raw, r"^s_cbranch_scc1 label_skipPGR2_1 ")
  return i


def test_odd_waves_touch_after_the_prologue(gfx1250_iim, assembler):
  """When the odd waves have lanes for every column of the tile (oddWaveColumns), lane l of wave 2j + 1 touches column
  j * c + l after the prologue and the even waves none: the decide clears an even wave's lane mask."""
  odd = lambda nt, mt1: GL2WritePrefetch.oddWaveColumns({"NumThreads": nt, "WavefrontSize": 32, "MacroTile1": mt1,
                                                          "SuppressNoLoadLoop": False})
  assert (odd(128, 64), odd(128, 32), odd(64, 16), odd(128, 128), odd(32, 16), odd(256, 128)) == (32, 16, 16, None, None, 32)
  lines, asm = _emit(gfx1250_iim, assembler, **_NLL_SHAPES["odd_waves"][0])
  assert "_MT128x64x" in _name(asm)
  start, stop = _decides(lines)["PGR2"]
  raw = asm.splitlines()
  assert any(raw[i].rstrip().endswith("// an even wave touches nothing") for i in range(start, stop))
  assert any(raw[i].rstrip().endswith("// odd wave") for i in range(start, stop))


@pytest.mark.parametrize("seed", range(2))
def test_pgr1_entry_decides_on_the_loop_path(gfx1250_iim, assembler, seed):
  """PrefetchGlobalRead 1 with an ENTRY block and no tail loop (pgr1LoopDecide): one K-tile is touched at entry, so
  openLoop's test for one K-tile jumps past the no-load loop's touch and the decide sits on the path that enters the
  loop; n >= 2 touches the dword T of each column once after label_LoopEndL, n = 1 runs no W code there."""
  lines, asm = _emit(gfx1250_iim, assembler, PrefetchGlobalRead=1, **_ENTRY)
  skip = _first(lines, r"^s_cbranch_scc1 label_PGLW_Touched\w*$")
  past = lines[skip].split()[1]
  decided = _first(lines, r"^label_PGLW_Decided\w*:$", skip)
  head = _first(lines, r"^label_LoopBeginL:$")
  end = _first(lines, r"^label_LoopEndL:$")
  touched = _first(lines, r"^%s:$" % past, end)
  assert skip < decided < head < end < touched
  assert not [i for i in range(skip) if re.match(r"^label_PGLW_Decided\w*:$", lines[i])]
  rng = random.Random(seed)
  for _ in range(30):
    M, N = rng.choice([128, 200, 1000, 1024 + 7]), rng.choice([1, 100, 128, 300])
    ldd = rng.choice([M, (M + 127) // 128 * 128])
    addr = (rng.randint(1 << 32, 1 << 40) & ~0xff) + rng.choice([0, 0, 64])
    n = rng.choice([2, 3, 5])
    wg0, wg1 = rng.randint(0, (M + 127) // 128 - 1), rng.randint(0, (N + 127) // 128 - 1)
    sgprs = dict(_args(M, N, 64 * n, ldd, addr), **{"WorkGroup0": wg0, "WorkGroup1": wg1, "WorkGroup2": 0, "LoopCounterL": n})
    got = []
    for wave in range(8):
      w = _Wave(asm, sgprs, [wave * 32 + ln for ln in range(32)])
      assert w.run(lines, skip + 1, decided + 1) is None
      w.run(lines, end + 1, touched)
      assert w.exec == M32, "EXEC not restored after the touch"
      got += w.atomics
    assert sorted(a for a, _ in got) == sorted(_rule(M, N, 128, 128, wg0, wg1, ldd, addr)), (M, N, ldd, n, wg0, wg1)


def test_decides_behind_the_last_tensor_load_and_touches_in_line(gfx1250_iim, assembler):
  """SuppressNoLoadLoop=0: n >= 2 decides on the prologue's path of the second K-tile, behind its tensor load and
  ahead of the joins the waits for the K-tiles go to, and touches in line right after label_LoopEndL; n = 1 decides
  and touches in line on the path of one K-tile, ahead of the wait for its K-tile. No touch blocks, nothing behind
  label_toPGR1."""
  lines, asm = _emit(gfx1250_iim, assembler)
  paths = _decides(lines)
  for name, (start, stop) in paths.items():
    body = lines[start:stop]
    decided = [i for i, l in enumerate(body) if re.match(r"^label_PGLW_Decided\w*:$", l)]
    assert len(decided) == 1, name
    # The wait for the K-tile (one K-tile: the join's own) comes behind the decision.
    assert not [l for l in body[:decided[0]] if re.match(r"^(s_wait_tensorcnt|s_barrier|ds_)", l)], (name, body)
  start, stop = paths["PGR2"]
  assert lines[start].startswith("tensor_load_to_lds ")
  assert not [l for l in lines[start + 1:stop] if l.startswith("tensor_")]
  start, stop = paths["one K-tile"]
  assert len(_atomics(lines[start:stop])) == 1
  end = _first(lines, r"^label_LoopEndL:$")
  assert re.match(r"^s_cmp_eq_u32 s\d+, 0$", lines[end + 1])
  assert _atomics(lines[end:_first(lines, r"^label_PGLW_Touched\w*:$", end)])
  assert "PGLW_Touch:" not in asm and "PGLW_BlocksEnd" not in asm
  toPGR1 = _first(lines, r"^label_toPGR1:$")
  assert "PGLW" not in "\n".join(lines[toPGR1:toPGR1 + 4])
  _noLoopHeadButTheHead(lines)


def test_wave_split_loop_hooks_of_both_loops(gfx1250_iim, assembler):
  """HalfPLR with a cluster barrier gets the unroll loop split by wave: the waves other than 0 run a copy whose
  hooks branch to the same touch blocks, which return into the loop of wave 0. The decide lets wave 0 alone set a
  trigger; its blocks touch every column in passes of 32 lanes."""
  lines, asm = _emit(gfx1250_iim, assembler, HalfPLR=1, **_ENTRY)
  assert "_SNLL1_" in _name(asm) and _first(lines, r"^label_LoopBeginL_CBWave0:$")
  decided = _first(lines, r"^label_PGLW_Decided\w*:$")
  wave = _first(lines, r"^s_cmp_lg_u32 s\[sgprWaveIdx\], 0$")
  assert wave < decided and re.match(r"^s_cbranch_scc1 label_PGLW_Decided\w*$", lines[wave + 1])
  hooks = [i for i, l in enumerate(lines) if re.match(r"^s_cmp_eq_u32 s\[sgprLoopCounterL\], s\d+$", l)]
  waveNz = [i for i in hooks if "_CBWaveNz_" in lines[i + 2]]
  assert len(hooks) == 6 and len(waveNz) == 3
  start, stop = _blockSpace(lines)
  for i in hooks:
    block = _first(lines, r"^%s:$" % re.match(r"^s_cbranch_scc1 (label_PGLW_Touch\w*)$", lines[i + 1]).group(1))
    assert start <= block < stop and len(_atomics(lines[slice(*_block(lines, lines[block][:-1]))])) == 128 // 32


@pytest.mark.parametrize("seed, halfPLR", [(0, 1), (1, 2), (2, 3), (3, 3)])
def test_wave_split_loop_wave0_touches_the_lines_of_the_rule(gfx1250_iim, assembler, seed, halfPLR):
  """In the wave-split loop the waves other than 0 never take a hook (their trigger stays -1); wave 0 touches the
  dword T of each column of the work-group once, also for an edge tile, after n = 2, 3, 4 or 7 K-tiles, at the end of
  the copy whose decremented counter is min(n - 1, PrefetchGlobalRead)."""
  lines, asm = _emit(gfx1250_iim, assembler, HalfPLR=halfPLR, **_ENTRY)
  init, pgr2 = _init(asm), _decides(lines)["PGR2"]
  hooks = [i for i, l in enumerate(lines) if re.match(r"^s_cmp_eq_u32 s\[sgprLoopCounterL\], s\d+$", l)]
  rng = random.Random(seed)
  for _ in range(30):
    M, N = rng.choice([128, 200, 250, 1000, 1024 + 7]), rng.choice([1, 31, 100, 128, 300])
    ldd = rng.choice([M, (M + 127) // 128 * 128])
    addr = (rng.randint(1 << 32, 1 << 40) & ~0xff) + rng.choice([0, 0, 0, 64])
    n = rng.choice([2, 3, 4, 7])
    wg0, wg1 = rng.randint(0, (M + 127) // 128 - 1), rng.randint(0, (N + 127) // 128 - 1)
    got = []
    for wave in range(8):
      sgprs = dict(_args(M, N, 64 * n, ldd, addr), **{"WorkGroup0": wg0, "WorkGroup1": wg1, "WorkGroup2": 0,
                                                       "LoopCounterL": n, "WaveIdx": wave})
      w = _Wave(asm, sgprs, [wave * 32 + ln for ln in range(32)])
      assert w.run(lines, init, init + 1) is None and w.run(lines, *pgr2) is None
      mine = [i for i in hooks if ("_CBWaveNz_" in lines[i + 2]) == (wave != 0)]
      for itn, c in enumerate(range(n - 1, 0, -1)):
        w.s[w.syms["sgprLoopCounterL"]] = c
        go = w.run(lines, mine[itn % 3], mine[itn % 3] + 2)
        if go:
          assert wave == 0 and c == min(n - 1, 2), (wave, n, c)
          w.run(lines, *_block(lines, go))
          assert w.exec == M32, "EXEC not restored after wave 0's touch"
      got += w.atomics
    assert all(data == 0 for _, data in got)
    assert sorted(a for a, _ in got) == sorted(_rule(M, N, 128, 128, wg0, wg1, ldd, addr)), (M, N, ldd, n, wg0, wg1)


def _memorySkeleton(asm):
  """The waits (but s_wait_alu), barriers and memory instructions in order, register numbers masked, without
  PrefetchGL2Write's atomics."""
  out = []
  for line in asm.splitlines():
    line = line.split("//")[0].strip()
    if not re.match(r"^(s_wait_|s_barrier|ds_|tensor_|buffer_|global_|s_load|s_buffer_load)", line) \
        or line.startswith(("s_wait_alu", "global_atomic_add_u32 ")):
      continue
    out.append(re.sub(r"\b([sv])(\d+|\[\d+:\d+\]|\[\d+-256\])", r"\1R", line))
  return out


@pytest.mark.parametrize("overrides", [{}, _ONE_LOOP, _ENTRY, {"PrefetchGlobalRead": 1}, dict(HalfPLR=1, **_ENTRY),
                                       {"mi": [16, 16, 32, 1, 1, 4, 2, 2, 2], "WorkGroup": [16, 8, 1]},
                                       dict(PrefetchGlobalRead=1, **_ENTRY)],
                         ids=["snll0_pgr2", "snll1_halfplr", "entry", "pgr1", "wave_split", "odd_waves", "pgr1_entry"])
def test_waits_and_memory_instructions_keep_their_order(gfx1250_iim, assembler, overrides):
  """W adds its atomics and keeps the waits, barriers and memory instructions of the kernel, in their order: the
  branches of the decide must not merge the joins the waits for the prologue's loads are placed at. (The schedule of
  the other instructions among them may change, e.g. in the unroll loop of a HalfPLR kernel.)"""
  base = _memorySkeleton(_emit(gfx1250_iim, assembler, PrefetchGL2Write=0, **overrides)[1])
  withW = _memorySkeleton(_emit(gfx1250_iim, assembler, **overrides)[1])
  assert withW == base


# --- emulation of the emitted code -----------------------------------------------------------------------------

class _Wave:
  """The SALU / VALU of the W code for one wave of 32 lanes: named sgprs from the .set lines."""

  def __init__(self, asm, sgprs, serial):
    self.syms = {}
    for m in re.finditer(r"^\.set (\w+), (\d+)$", asm, re.M):
      self.syms.setdefault(m.group(1), int(m.group(2)))
    self.s, self.v, self.scc, self.exec, self.msb = {}, {}, 0, M32, 0
    for name, value in sgprs.items():
      base, _, off = name.partition("+")
      self.s[self.syms["sgpr" + base] + int(off or 0)] = value
    self.v[self.syms["vgprSerial"]] = serial
    self.atomics, self.ran = [], []

  def _sidx(self, op):
    m = re.match(r"^s\[sgpr(\w+)(?:\+(\d+))?\]$", op) or re.match(r"^sgpr(\w+)(?:\+(\d+))?$", op)
    if m:
      return self.syms["sgpr" + m.group(1)] + int(m.group(2) or 0)
    m = re.match(r"^s(\d+)$", op)
    if m:
      return int(m.group(1))
    m = re.match(r"^s\[(\d+):(\d+)\]$", op)
    return int(m.group(1)) if m else op

  def _vidx(self, op, field):
    m = re.match(r"^v(\d+)$", op) or re.match(r"^v\[vgpr(\w+)(-\d+)?\]$", op) or re.match(r"^v\[(\d+)(-\d+)?\]$", op)
    base = int(m.group(1)) if m.group(1).isdigit() else self.syms["vgpr" + m.group(1)]
    return base + int(m.lastindex == 2 and m.group(2) or 0) + 256 * ((self.msb >> field) & 3)

  def _rd(self, op):
    if op in ("exec_lo", "exec"):
      return self.exec
    i = self._sidx(op)
    if isinstance(i, int):
      return self.s[i]
    if op.startswith("ttmp"):
      return self.s[op]
    return int(op, 0) & M32

  def _rd64(self, op):
    i = self._sidx(op)
    return self.s[i] | (self.s[i + 1] << 32)

  def _wr(self, op, value):
    if op in ("exec_lo", "exec"):
      self.exec = value & M32
      return
    self.s[self._sidx(op)] = value & M32

  def run(self, lines, start, stop):
    """From line start until a branch leaves [start, stop) or the line stop: the label it reaches."""
    labels = {l[:-1]: i for i, l in enumerate(lines) if re.match(r"^\w+:$", l)}
    sx = lambda x: x - (1 << 32) if x & 0x80000000 else x
    i = start
    while i < stop:
      line, i = lines[i], i + 1
      if not line or line.endswith(":") or line.startswith((".", "s_delay_alu", "s_wait_", "s_nop", "v_nop")):
        continue
      if line.startswith(("s_barrier", "ds_", "tensor_")):  # the prologue's, scheduled into the decide
        continue
      mn, _, rest = line.partition(" ")
      ops = [o.strip() for o in rest.split(", ")] if rest else []
      self.ran.append(mn)
      if mn == "s_set_vgpr_msb":
        self.msb = int(ops[0], 0) & 0xff
      elif mn in ("s_cbranch_scc1", "s_cbranch_scc0", "s_branch"):
        if mn == "s_branch" or self.scc == (mn == "s_cbranch_scc1"):
          i = labels[ops[0]]
          if not start <= i < stop:
            return ops[0]
      elif mn.startswith("s_cmp_"):
        a, b = self._rd(ops[0]), self._rd(ops[1])
        if mn.endswith("i32"):
          a, b = sx(a), sx(b)
        self.scc = int({"eq": a == b, "lg": a != b, "lt": a < b, "le": a <= b, "gt": a > b,
                        "ge": a >= b}[mn.split("_")[2]])
      elif mn == "global_atomic_add_u32":
        base = self._rd64(ops[2].split()[0])
        off, data = self._vidx(ops[0], 0), self._vidx(ops[1], 2)
        # SADDR + the VGPR offset as a signed 32-bit value
        self.atomics += [((base + sx(self.v[off][ln])) & M64, self.v[data][ln]) for ln in range(32) if self.exec >> ln & 1]
      elif mn == "v_readfirstlane_b32":
        self._wr(ops[0], self.v[self._vidx(ops[1], 0)][0])
      elif mn in ("v_mul_lo_u32", "v_mov_b32", "v_and_b32", "v_add_nc_u32", "v_add_u32"):
        src = [self.v[self._vidx(o, f)] if o.startswith("v") else [self._rd(o)] * 32 for o, f in zip(ops[1:], (0, 2))]
        op = {"v_mul_lo_u32": lambda a, b: a * b, "v_and_b32": lambda a, b: a & b, "v_add_nc_u32": lambda a, b: a + b,
              "v_add_u32": lambda a, b: a + b}.get(mn)
        self.v[self._vidx(ops[0], 6)] = [x & M32 for x in (src[0] if mn == "v_mov_b32" else
                                                          [op(a, b) for a, b in zip(*src)])]
      elif mn == "s_lshl_b64":
        x = (self._rd64(ops[1]) if not re.match(r"^-?\d+$", ops[1]) else int(ops[1])) << (self._rd(ops[2]) & 63)
        self._wr(ops[0], x)
        self.s[self._sidx(ops[0]) + 1] = (x >> 32) & M32
      else:
        a = [self._rd(o) for o in ops[1:]]
        if mn == "s_mov_b32":
          r = a[0]
        elif mn == "s_cselect_b32":
          r = a[0] if self.scc else a[1]
        elif mn == "s_and_b32":
          r = a[0] & a[1]; self.scc = int(r != 0)
        elif mn == "s_or_b32":
          r = a[0] | a[1]; self.scc = int(r != 0)
        elif mn == "s_xor_b32":
          r = a[0] ^ a[1]; self.scc = int(r != 0)
        elif mn == "s_add_u32":
          r = a[0] + a[1]; self.scc = int(r > M32)
        elif mn == "s_addc_u32":
          r = a[0] + a[1] + self.scc; self.scc = int(r > M32)
        elif mn in ("s_sub_u32", "s_sub_i32"):
          r = a[0] - a[1] if mn == "s_sub_u32" else sx(a[0]) - sx(a[1])
        elif mn == "s_min_i32":
          r = min(sx(a[0]), sx(a[1]))
        elif mn == "s_max_i32":
          r = max(sx(a[0]), sx(a[1]))
        elif mn == "s_min_u32":
          r = min(a)
        elif mn == "s_mul_i32":
          r = a[0] * a[1]
        elif mn == "s_mul_hi_u32":
          r = (a[0] * a[1]) >> 32
        elif mn == "s_lshl_b32":
          r = a[0] << (a[1] & 31)
        elif mn == "s_lshr_b32":
          r = a[0] >> (a[1] & 31); self.scc = int(r != 0)
        elif mn == "s_bfe_u32":
          r = (a[0] >> (a[1] & 31)) & ((1 << ((a[1] >> 16) & 0x7f)) - 1)
        elif re.match(r"^s_lshl\d_add_u32$", mn):
          r = (a[0] << int(mn[6])) + a[1]
        else:
          raise AssertionError("not emulated: " + line)
        self._wr(ops[0], r)
    return None


def _block(lines, label):
  """[start, stop) of a touch block: its label .. its branch back."""
  start = _first(lines, r"^%s:$" % label)
  return start, _first(lines, r"^s_branch ", start) + 1


def _rule(M, N, mt0, mt1, wg0, wg1, ldd, base, bpe=2):
  """The dwords the rule touches for the work-group: per column, T = E & ~255 when T >= A and E & 255 >= 4."""
  rows, cols = min(M - wg0 * mt0, mt0), min(N - wg1 * mt1, mt1)
  if rows * bpe < 4 or cols < 1 or base % LINE or ldd * bpe % LINE:
    return set()
  a, e = wg0 * mt0 * bpe, (wg0 * mt0 + rows) * bpe
  t = e & ~(LINE - 1)
  if t < a or e & (LINE - 1) < 4:
    return set()
  return {base + (wg1 * mt1 + c) * ldd * bpe + t for c in range(cols)}


def _args(M, N, K, ldd, addr, argType=0, gsu=1, batches=1, bsd=None):
  return {"SizesFree+0": M, "SizesFree+1": N, "SizesFree+2": batches, "SizesSum+0": K, "StridesD+0": ldd,
          "StridesD+1": ldd * N if bsd is None else bsd, "AddressD+0": addr & M32, "AddressD+1": addr >> 32,
          "ArgType": argType, "GSU": gsu}


@pytest.mark.parametrize("seed", range(3))
def test_entry_touches_the_lines_of_the_rule(gfx1250_iim, assembler, seed):
  """The ENTRY test and block touch, for K <= DepthU, the dword T of each column of the work-group, once, with 0, the
  waves that the test lets through being enough; nothing for K > DepthU, a launch without clusters or with clusters of
  another shape, ArgType != 0 or GSU > 1."""
  lines, asm = _emit(gfx1250_iim, assembler, **_ENTRY)
  getreg, branch = _entryTest(lines)
  cid = int(re.match(r"^s_getreg_b32 s(\d+),", lines[getreg]).group(1))
  stop = _first(lines, r"^label_EnableCluster:$")
  argTypeRaw = None
  rng = random.Random(seed)
  for _ in range(60):
    M, N = rng.choice([128, 200, 250, 1000, 1024 + 7]), rng.choice([1, 100, 128, 300])
    ldd = rng.choice([M, (M + 127) // 128 * 128, (M + 127) // 128 * 128 + 128])
    addr = rng.choice([(rng.randint(1 << 32, 1 << 40) & ~0xff) + rng.choice([0, 0, 0, 64]), (1 << 40) - 256])
    launch = rng.choice(["cluster", "cluster", "none", "other"])
    argType, gsu = rng.choice([(0, 1), (0, 1), (0, 1), (1, 1), (0, 2)])
    K = rng.choice([64, 64, 64, 1, 65, 200])
    wg0, wg1 = rng.randint(0, (M + 127) // 128 - 1), rng.randint(0, (N + 127) // 128 - 1)
    cx = 2 if launch == "cluster" else 4
    sgprs = _args(M, N, K, ldd, addr, argType, gsu)
    got = []
    for wave in range(8):
      w = _Wave(asm, dict(sgprs, WaveIdx=wave), [wave * 32 + ln for ln in range(32)])
      w.s["ttmp9"] = wg0 // cx if launch != "none" else wg0
      w.s["ttmp6"] = (wg0 % cx) | ((cx - 1) << 12) if launch != "none" else 0
      w.s["ttmp7"] = wg1
      w.s[cid] = 0 if launch == "none" else 1
      if argTypeRaw is None:
        argTypeRaw = int(re.search(r"^s_cmp_lg_u32 s(\d+), 0$", "\n".join(lines[getreg:stop]), re.M).group(1))
      w.s[argTypeRaw] = argType
      _runEntry(w, lines)
      assert w.exec == M32, "EXEC not restored after the touch"
      got += w.atomics
    plain = launch == "cluster" and argType == 0 and gsu == 1 and K <= 64
    expect = _rule(M, N, 128, 128, wg0, wg1, ldd, addr) if plain else set()
    assert all(data == 0 for _, data in got)
    assert sorted(a for a, _ in got) == sorted(expect), (M, N, ldd, addr % 256, launch, argType, gsu, wg0, wg1)


# bf16 D, 128x128 tile of 8 waves (one pass); 128x256 tile of 4 waves (MacroTile1 > NumThreads: two passes); f32 D
# (bpe 4); PrefetchGlobalRead 1 (one decide, the in-line touch for every n); 128x64 tile of 4 waves (the odd waves touch);
# 64x1024 tile of 4 waves (eight passes: no bound on MacroTile1)
_NLL_SHAPES = {"one_pass": ({}, 128, 128, 8, 2), "two_passes": ({"mi": [16, 16, 32, 1, 1, 4, 8, 2, 2], "WorkGroup": [16, 8, 1]},
               128, 256, 4, 2), "f32_d": ({"ProblemType": {"DestDataType": "S"}}, 128, 128, 8, 4),
               "pgr1": ({"PrefetchGlobalRead": 1}, 128, 128, 8, 2),
               "odd_waves": ({"mi": [16, 16, 32, 1, 1, 4, 2, 2, 2], "WorkGroup": [16, 8, 1]}, 128, 64, 4, 2),
               "eight_passes": ({"mi": [16, 16, 32, 1, 1, 2, 32, 2, 2], "WorkGroup": [16, 8, 1], "DepthU": 32}, 64, 1024, 4, 2)}


def _decidePgr1(lines, asm):
  """[start, stop) of the decide behind the K-tile of PrefetchGlobalRead 1: from its "no touch" to its label."""
  decided = _first(lines, r"^label_PGLW_Decided\w*:$")
  raw = asm.splitlines()
  start = max(i for i in range(decided) if raw[i].rstrip().endswith("// no touch"))
  assert re.match(r"^s_mov_b32 s\d+, 0$", lines[start])
  return start, decided + 1


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("shape", list(_NLL_SHAPES))
def test_no_load_loop_touches_the_lines_of_the_rule(gfx1250_iim, assembler, seed, shape):
  """n >= 2: the decide on the prologue's path of the second K-tile and the in-line touch after label_LoopEndL; n = 1:
  the prologue's path of one K-tile decides and touches (PrefetchGlobalRead 1: one decide and the in-line touch for
  every n). The dword T of each column of the work-group, once, from WorkGroup0/1/2: for MacroTile1 > NumThreads in two
  passes of NumThreads columns, for a batch other than 0 in its own D, for 4-byte D elements, for a D whose low half
  the offsets carry past 2^32; nothing for ArgType != 0 or GSU > 1. All lanes on after the touch."""
  overrides, mt0, mt1, waves, bpe = _NLL_SHAPES[shape]
  lines, asm = _emit(gfx1250_iim, assembler, **overrides)
  assert _name(asm).count("_MT%ux%ux" % (mt0, mt1)) == 1
  assert len(_atomics(lines[_first(lines, r"^label_LoopEndL:$"):])) >= (2 if mt1 > 32 * waves else 1)
  pgr1 = shape == "pgr1"
  paths = {"PGR1": _decidePgr1(lines, asm)} if pgr1 else _decides(lines)
  end = _first(lines, r"^label_LoopEndL:$")
  touched = _first(lines, r"^label_PGLW_Touched\w*:$", end)
  rng = random.Random(seed)
  step = 256 // bpe
  for _ in range(40):
    M, N = rng.choice([128, 200, 250, 1000, 1024 + 7]), rng.choice([1, 100, 128, 300, 600])
    ldd = rng.choice([M, (M + step - 1) // step * step])
    addr = rng.choice([(rng.randint(1 << 32, 1 << 40) & ~0xff) + rng.choice([0, 0, 0, 64]), (1 << 40) - 256])
    n = rng.choice([1, 2, 5])
    batches, wg2 = rng.choice([(1, 0), (4, 0), (4, 3)])
    bsd = ldd * N + rng.choice([0, step, 7 * step])
    wg0, wg1 = rng.randint(0, (M + mt0 - 1) // mt0 - 1), rng.randint(0, (N + mt1 - 1) // mt1 - 1)
    argType, gsu = rng.choice([(0, 1), (0, 1), (0, 1), (1, 1), (0, 2)])
    sgprs = dict(_args(M, N, 64 * n, ldd, addr, argType, gsu, batches=batches, bsd=bsd),
                 **{"WorkGroup0": wg0, "WorkGroup1": wg1, "WorkGroup2": wg2, "LoopCounterL": n})
    got = []
    for wave in range(waves):
      w = _Wave(asm, sgprs, [wave * 32 + ln for ln in range(32)])
      if pgr1 or n >= 2:
        assert w.run(lines, *paths["PGR1" if pgr1 else "PGR2"]) is None
        w.run(lines, end + 1, touched)
      else:
        assert w.run(lines, *paths["one K-tile"]) is None
      assert w.exec == M32, "EXEC not restored after the touch"
      got += w.atomics
    assert all(data == 0 for _, data in got)
    plain = argType == 0 and gsu == 1
    expect = _rule(M, N, mt0, mt1, wg0, wg1, ldd, addr + wg2 * bsd * bpe, bpe) if plain else set()
    assert sorted(a for a, _ in got) == sorted(expect), (shape, M, N, ldd, addr, n, wg0, wg1, wg2, argType, gsu)


@pytest.mark.parametrize("seed", range(2))
def test_suppress_no_load_loop_touches_after_the_last_load(gfx1250_iim, assembler, seed):
  """SuppressNoLoadLoop=1 (HalfPLR, no wave-split loop): every wave touches its columns exactly once, at the end of
  the copy whose decremented counter is the trigger min(n - 1, PrefetchGlobalRead), the copies taken in turn; nothing
  for n = 1."""
  lines, asm = _emit(gfx1250_iim, assembler, **_ONE_LOOP)
  assert "_SNLL1_" in _name(asm) and "_CBWave" not in asm
  init, pgr2 = _init(asm), _decides(lines)["PGR2"]
  hooks = [i for i, l in enumerate(lines) if re.match(r"^s_cmp_eq_u32 s\[sgprLoopCounterL\], s\d+$", l)]
  assert len(hooks) == 3
  rng = random.Random(seed)
  for _ in range(30):
    M, N = rng.choice([128, 200, 1000, 1024 + 7]), rng.choice([1, 100, 128, 300])
    ldd = rng.choice([M, (M + 127) // 128 * 128])
    addr = (rng.randint(1 << 32, 1 << 40) & ~0xff) + rng.choice([0, 0, 64])
    n = rng.choice([1, 2, 3, 4, 7])
    wg0, wg1 = rng.randint(0, (M + 127) // 128 - 1), rng.randint(0, (N + 127) // 128 - 1)
    sgprs = dict(_args(M, N, 64 * n, ldd, addr), **{"WorkGroup0": wg0, "WorkGroup1": wg1, "WorkGroup2": 0, "LoopCounterL": n})
    expect = _rule(M, N, 128, 128, wg0, wg1, ldd, addr) if n >= 2 else set()
    got = []
    for wave in range(8):
      w = _Wave(asm, sgprs, [wave * 32 + ln for ln in range(32)])
      assert w.run(lines, init, init + 1) is None
      if n >= 2:
        assert w.run(lines, *pgr2) is None
      for itn, c in enumerate(range(n - 1, 0, -1)):
        w.s[w.syms["sgprLoopCounterL"]] = c
        before = len(w.atomics)
        go = w.run(lines, hooks[itn % 3], hooks[itn % 3] + 2)
        if go:
          w.run(lines, *_block(lines, go))
          assert w.exec == M32, "EXEC not restored after the touch"
        if len(w.atomics) > before:
          assert c == min(n - 1, 2), (n, c)
      got += w.atomics
    assert sorted(a for a, _ in got) == sorted(expect), (M, N, ldd, n, wg0, wg1)


@pytest.mark.parametrize("ldd, touches", [(8388480, True), (8388608, False), (8454784, False), (16777088, False)])
def test_columns_of_a_pass_stay_below_2gib(gfx1250_iim, assembler, ldd, touches):
  """The SADDR form adds the VGPR offset, column * LDD * bpe, as a signed 32-bit value: a pass of NumThreads columns
  whose last one would reach 2^31 bytes skips the touch, else lane 127 would touch 4 GiB below D (bf16, NumThreads
  128, LDD from 8454784 up to 2^24); just below the limit every column is touched where the rule says."""
  lines, asm = _emit(gfx1250_iim, assembler, **_ENTRY)
  getreg, branch = _entryTest(lines)
  cid = int(re.match(r"^s_getreg_b32 s(\d+),", lines[getreg]).group(1))
  stop = _first(lines, r"^label_EnableCluster:$")
  argTypeRaw = int(re.search(r"^s_cmp_lg_u32 s(\d+), 0$", "\n".join(lines[getreg:stop]), re.M).group(1))
  M, N, addr = 1000, 300, (1 << 40) + (1 << 36)
  sgprs = _args(M, N, 64, ldd, addr)
  got = []
  for wave in range(4):
    w = _Wave(asm, dict(sgprs, WaveIdx=wave), [wave * 32 + ln for ln in range(32)])
    # WorkGroup0 7 = cluster 3 * 2 + 1: rows 896..999, a segment that ends inside a line; WorkGroup1 0
    w.s["ttmp9"], w.s["ttmp6"], w.s["ttmp7"], w.s[cid], w.s[argTypeRaw] = 3, 1 | (1 << 12), 0, 1, 0
    _runEntry(w, lines)
    got += w.atomics
  expect = _rule(M, N, 128, 128, 7, 0, ldd, addr) if touches else set()
  assert len(expect) == 128 or not touches
  assert sorted(a for a, _ in got) == sorted(expect)
  assert all(addr <= a < addr + N * ldd * 2 for a, _ in got)


# --- resolution of the input value in solutions ----------------------------------------------------------------


@pytest.mark.parametrize("value, overrides, expected", [
  (-1, _ENTRY, 1), (-1, {"ClusterDim": [1, 1]}, 0), (1, {}, 1), (0, _ENTRY, 0),
])
def test_pre_derived_solution_resolves_the_input(gfx1250_iim, assembler, value, overrides, expected):
  """A solution loaded with AssignedDerivedParameters=True (--solution-pool) skips the derivation; its PrefetchGL2Write
  is resolved there as well: the value and the kernel of the derived solution."""
  from tensilelite.SolutionStructs.Solution import Solution
  derived = Solution(_params(gfx1250_iim, **dict(overrides, PrefetchGL2Write=value)), False, True, False, assembler,
                     gfx1250_iim)
  assert derived["Valid"] and derived["PrefetchGL2Write"] == expected
  state = dict(derived._state, PrefetchGL2Write=value, AssignedDerivedParameters=True)
  loaded = Solution(state, False, True, False, assembler, gfx1250_iim)
  assert loaded["PrefetchGL2Write"] == expected
  _, asm = emit_asm(gfx1250_iim, assembler, state)
  assert asm and bool(_atomics(asm.splitlines() and [l.split("//")[0].strip() for l in asm.splitlines()])) == (expected > 0)


def test_resolved_with_depthu_minus_1(gfx1250_iim, assembler):
  """A TN BF16 cluster kernel of DepthU -1 resolves PrefetchGL2Write once its DepthU is chosen."""
  from tensilelite.SolutionStructs.Solution import Solution
  sol = Solution(_params(gfx1250_iim, **dict(_ENTRY, DepthU=-1, PrefetchGL2Write=-1)), False, True, False, assembler,
                 gfx1250_iim)
  assert sol["Valid"] and sol["DepthU"] > 0 and sol["PrefetchGL2Write"] == 1


def test_gfx1250_names_carry_pglw1_when_on(gfx1250_iim, assembler):
  """A gfx1250 name carries PGLW1 when the touches are in and nothing when they are not: 0 and an auto 0 give the name of
  a kernel without the parameter. A logic file's solution that holds the input -1 or lacks the key, with the raw
  ProblemType and the file's ArchitectureName merge_library and geko name it with, is named as the library build
  resolves it, off for gfx1250-strict. Other architectures leave the key out."""
  from tensilelite.SolutionStructs.Naming import getKernelNameMin, getSolutionNameMin
  for overrides, resolved in ((_ENTRY, 1), ({"ClusterDim": [1, 1]}, 0)):
    sol, raw = _loadedState(gfx1250_iim, assembler, **dict(overrides, PrefetchGL2Write=-1))
    assert sol["PrefetchGL2Write"] == resolved
    names = (getSolutionNameMin(sol._state, False), getKernelNameMin(sol._state, False))
    assert all(("_PGLW1_" in name) == bool(resolved) and "PGLW0" not in name for name in names), names
    off, _ = _loadedState(gfx1250_iim, assembler, **dict(overrides, PrefetchGL2Write=0))
    offNames = (getSolutionNameMin(off._state, False), getKernelNameMin(off._state, False))
    assert offNames == tuple(name.replace("_PGLW1_", "_") for name in names), offNames
    for arch, value in (("gfx1250", resolved), (None, resolved), ("gfx1250-strict", 0)):
      for loaded in (dict(raw, PrefetchGL2Write=-1), {k: v for k, v in raw.items() if k != "PrefetchGL2Write"}):
        loaded["ArchitectureName"] = arch
        assert (getSolutionNameMin(loaded, False), getKernelNameMin(loaded, False)) == \
          (names if value else offNames), arch
    assert "PGLW" not in getSolutionNameMin(dict(sol._state, ISA=(9, 5, 0)), False)


def _loadedState(gfx1250_iim, assembler, **overrides):
  """(solution, its state as a logic file holds it: the raw ProblemType)."""
  from copy import deepcopy
  from tensilelite.SolutionStructs.Problem import problemTypeToEnum
  from tensilelite.SolutionStructs.Solution import Solution
  sol = Solution(_params(gfx1250_iim, **overrides), False, True, False, assembler, gfx1250_iim)
  assert sol["Valid"]
  pt = deepcopy(sol["ProblemType"].state)
  problemTypeToEnum(pt)
  return sol, dict(sol._state, ProblemType=pt, ISA=list(sol["ISA"]))


@pytest.mark.parametrize("arch, hint, value", [("gfx1250", {}, 1), ("gfx1250-strict", {}, 0),
                                               ("gfx1250", {"TemporalHint": 1}, 0), ("gfx1250", {"TemporalHint": 0}, 1),
                                               ("gfx1250", {"NonTemporal": 1}, 0)])
def test_merge_library_names_the_resolved_value(gfx1250_iim, assembler, arch, hint, value):
  """merge_library names the solutions of a logic file (PrefetchGL2Write absent: auto) with the value its architecture's
  library build resolves, and leaves no key of the naming in them. hint: a cache hint key of all the tensors, D's too,
  with no key of a single tensor in the file."""
  from tensilelite.merge_library import reNameSolutions
  sol, raw = _loadedState(gfx1250_iim, assembler, **dict(_ENTRY, PrefetchGL2Write=-1, **hint))
  assert arch == "gfx1250-strict" or sol["PrefetchGL2Write"] == value   # what the build of this gfx1250 kernel resolves
  raw = {k: v for k, v in raw.items() if k != "PrefetchGL2Write" and not k.startswith(("TemporalHint", "NonTemporal"))}
  data = {"ArchitectureName": arch, "ProblemType": raw.pop("ProblemType"), "Solutions": [dict(raw, **hint)]}
  reNameSolutions(data)
  sol = data["Solutions"][0]
  assert all(("_PGLW1_" in sol[key]) == bool(value) and "PGLW0" not in sol[key] for key in ("SolutionNameMin",
                                                                                              "KernelNameMin"))
  assert "ArchitectureName" not in sol and "ProblemType" not in sol


# --- a launch that touches nothing -----------------------------------------------------------------------------


@pytest.mark.parametrize("dataType, bpe", [("i8", 1), ("b", 2), ("s", 4), ("d", 8)])
def test_full_last_line_mask(dataType, bpe):
  """The one mask of M that _skipFullLastLine tests: (M * bpe) & 255 >= 4, for every element size."""
  from rocisa.code import Label, Module
  module = Module("skip")
  GL2WritePrefetch._skipFullLastLine(module, {"ProblemType": {"DestDataType": DataType(dataType)}}, 7, Label("Done", ""))
  mask = int(re.search(r"^s_and_b32 s7, s\[sgprSizesFree\+0\], (\S+)", str(module), re.M).group(1).rstrip(","), 0)
  assert re.search(r"^s_cbranch_scc0 label_Done\b", str(module), re.M)
  assert all(bool(M & mask) == ((M * bpe) & 255 >= 4) for M in range(1, 1025))


@pytest.mark.parametrize("path, overrides, bpe", [
  ("ENTRY", _ENTRY, 2), ("PGR2", {}, 2), ("one K-tile", {}, 2), ("PGR1", {"PrefetchGlobalRead": 1}, 2),
  ("PGR1, n >= 2", dict(_ENTRY, PrefetchGlobalRead=1), 2), ("PGR2", _ONE_LOOP, 2), ("PGR2", dict(_ENTRY, HalfPLR=1), 2),
  ("PGR2", {"ProblemType": {"DestDataType": "S"}}, 4),
])
def test_launch_with_a_full_last_line_skips_first(gfx1250_iim, assembler, path, overrides, bpe):
  """MacroTile0 * bpe a multiple of 256: only the last tile along M can touch, and only for (M * bpe) & 255 >= 4. Below
  that every work-group leaves the ENTRY test and the decide by their first branch, one s_and behind the values the hooks
  read (mask 0, trigger -1); from there on the decision is the rule's. Tiles larger than M included."""
  lines, asm = _emit(gfx1250_iim, assembler, **overrides)
  assert "_MT128x128x" in _name(asm)
  if path == "ENTRY":
    getreg, branch = _entryTest(lines)
    cid = int(re.match(r"^s_getreg_b32 s(\d+),", lines[getreg]).group(1))
    argTypeRaw = int(re.search(r"^s_cmp_lg_u32 s(\d+), 0$", "\n".join(lines[getreg:]), re.M).group(1))
  elif path.startswith("PGR1"):
    start, stop = _decidePgr1(lines, asm)
  else:
    start, stop = _decides(lines)[path]
  mask = None
  line, N, addr = 256 // bpe, 300, (1 << 40) + (1 << 36)
  for M in [q * line + r for q in (0, 1, 2, 8, 9) for r in (0, 1, 2, line - 1) if q * line + r]:
    ldd = (M + line - 1) // line * line
    for wg0 in range((M + 127) // 128):
      sgprs = dict(_args(M, N, 64 if path in ("ENTRY", "one K-tile") else 256, ldd, addr), **{"WaveIdx": 0})
      if path != "ENTRY":
        sgprs.update({"WorkGroup0": wg0, "WorkGroup1": 1, "WorkGroup2": 0, "LoopCounterL": 1 if path == "one K-tile" else 4})
      w = _Wave(asm, sgprs, list(range(32)))
      if path == "ENTRY":
        w.s["ttmp9"], w.s["ttmp6"], w.s["ttmp7"], w.s[cid], w.s[argTypeRaw] = wg0 // 2, (wg0 % 2) | (1 << 12), 1, 1, 0
        go = w.run(lines, getreg + 1, branch + 1)
      else:
        if "_SNLL1_" in _name(asm):
          w.run(lines, _init(asm), _init(asm) + 1)
        w.run(lines, start, stop)
        mask = mask or _hookSgpr(lines, asm)
      touches = bool(_rule(M, N, 128, 128, wg0, 1, ldd, addr, bpe))
      if (M * bpe) & 255 < 4:
        assert not touches
        assert w.ran[-2:] == ["s_and_b32", "s_cbranch_scc0"] and len(w.ran) <= (2 if path == "ENTRY" else 4), (M, w.ran)
      else:
        assert len(w.ran) > 4 and touches == (wg0 == (M - 1) // 128), (M, wg0)
      if path == "ENTRY":
        assert bool(go) and not go.startswith("label_PGLW_EntryDone") if touches else (go or "EntryDone").endswith("EntryDone")
      else:
        assert (w.s[mask[0]] != mask[1]) == touches, (M, wg0)


def _hookSgpr(lines, asm):
  """(SGPR, value for no touch) the hooks read: SuppressNoLoadLoop's trigger -1, else the first lane mask 0."""
  if "_SNLL1_" in _name(asm):
    return int(re.search(r"^s_cmp_eq_u32 s\[sgprLoopCounterL\], s(\d+)$", "\n".join(lines), re.M).group(1)), M32
  end = _first(lines, r"^label_LoopEndL:$")
  return int(re.match(r"^s_cmp_eq_u32 s(\d+), 0$", lines[end + 1]).group(1)), 0


def test_no_launch_skip_where_every_tile_can_touch(gfx1250_iim, assembler):
  """MacroTile0 * bpe not a multiple of 256 (MacroTile0 64, BF16): full tiles leave lines open too, no launch skip."""
  _, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 2, 4, 2, 2], **_ENTRY)
  assert "_MT64x128x" in _name(asm) and "(M * bpe) & 255 >= 4" not in asm
  assert "(M * bpe) & 255 >= 4" in _emit(gfx1250_iim, assembler, **_ENTRY)[1]


@pytest.mark.parametrize("mi, mt0, M, wg0, touches", [
  (None, 128, 1000, 7, True),                                            # the control: a segment that ends in a line
  (None, 128, (1 << 30) + 1000, ((1 << 30) + 999) // 128, False),       # M * bpe >= 2^31 bytes: skipped
  ([16, 16, 32, 1, 1, 2, 4, 2, 2], 64, 193, 3, False),                  # one row: R = 2 bytes < 4, in another's line
])
def test_entry_skips_m_past_2gib_and_short_segments(gfx1250_iim, assembler, mi, mt0, M, wg0, touches):
  """The ENTRY block skips M * bpe >= 2^31 bytes (the SADDR form adds signed 32-bit offsets), and a column segment
  shorter than the touched dword (R < 4 bytes), whose dword would be another work-group's."""
  lines, asm = _emit(gfx1250_iim, assembler, **dict(_ENTRY, **({"mi": mi} if mi else {})))
  assert "_MT%ux" % mt0 in _name(asm)
  getreg, branch = _entryTest(lines)
  cid = int(re.match(r"^s_getreg_b32 s(\d+),", lines[getreg]).group(1))
  stop = _first(lines, r"^label_EnableCluster:$")
  argTypeRaw = int(re.search(r"^s_cmp_lg_u32 s(\d+), 0$", "\n".join(lines[getreg:stop]), re.M).group(1))
  N, ldd, addr = 300, 1024, (1 << 40) + (1 << 36)
  got = []
  for wave in range(4):
    w = _Wave(asm, dict(_args(M, N, 64, ldd, addr), WaveIdx=wave), [wave * 32 + ln for ln in range(32)])
    w.s["ttmp9"], w.s["ttmp6"], w.s["ttmp7"], w.s[cid], w.s[argTypeRaw] = wg0 // 2, (wg0 % 2) | (1 << 12), 0, 1, 0
    _runEntry(w, lines)
    got += w.atomics
  expect = _rule(M, N, mt0, 128, wg0, 0, ldd, addr) if touches else set()
  assert expect or not touches
  assert sorted(a for a, _ in got) == sorted(expect)


@pytest.mark.parametrize("M", [193, 194, 250])
def test_no_load_loop_skips_a_segment_shorter_than_the_dword(gfx1250_iim, assembler, M):
  """n >= 2 decides behind the prologue without the ENTRY test: work-group 3 of MacroTile0 64 (BF16, a column segment
  that starts 128 bytes into a line) touches nothing, also for one row (R = 2 bytes, ending 130 bytes into the line),
  whose dword would be the work-group's before."""
  lines, asm = _emit(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 2, 4, 2, 2], **_ENTRY)
  assert "_MT64x128x" in _name(asm)
  paths = _decides(lines)
  end = _first(lines, r"^label_LoopEndL:$")
  touched = _first(lines, r"^label_PGLW_Touched\w*:$", end)
  ldd, addr = 256, 1 << 40
  sgprs = dict(_args(M, 300, 128, ldd, addr), **{"WorkGroup0": 3, "WorkGroup1": 1, "WorkGroup2": 0, "LoopCounterL": 2})
  got = []
  for wave in range(4):
    w = _Wave(asm, sgprs, [wave * 32 + ln for ln in range(32)])
    assert w.run(lines, *paths["PGR2"]) is None
    w.run(lines, end + 1, touched)
    got += w.atomics
  assert not _rule(M, 300, 64, 128, 3, 1, ldd, addr) and not got


@pytest.mark.parametrize("hint", [{"TemporalHintD": 1}, {"NonTemporalD": 2}])
def test_off_for_d_stores_with_a_cache_hint(gfx1250_iim, assembler, capsys, hint):
  """A TN BF16 cluster kernel whose D stores carry a cache hint (th:TH_STORE_NT for TemporalHintD 1): auto resolves into
  0, the kernel of 0; 1 is rejected (a non-temporal store to a touched line is slow)."""
  linesA, asmA = _emit(gfx1250_iim, assembler, PrefetchGL2Write=-1, **dict(_ENTRY, **hint))
  assert asmA == _emit(gfx1250_iim, assembler, PrefetchGL2Write=0, **dict(_ENTRY, **hint))[1] and not _atomics(linesA)
  capsys.readouterr()
  sol, asm = emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, **dict(_ENTRY, **hint)))
  assert not asm and not sol.get("Valid") and "without cache hints" in capsys.readouterr().out


# --- review additions --------------------------------------------------------------------------------------------


def _entryRun(lines, asm, sgprs, waves, wg0, wg1, cx=2):
  """The ENTRY test and block of every wave for a launch of the compile-time clusters (cx x 1): the atomics, EXEC on."""
  getreg, branch = _entryTest(lines)
  cid = int(re.match(r"^s_getreg_b32 s(\d+),", lines[getreg]).group(1))
  stop = _first(lines, r"^label_EnableCluster:$")
  argTypeRaw = int(re.search(r"^s_cmp_lg_u32 s(\d+), 0$", "\n".join(lines[getreg:stop]), re.M).group(1))
  got = []
  for wave in range(waves):
    w = _Wave(asm, dict(sgprs, WaveIdx=wave), [wave * 32 + ln for ln in range(32)])
    w.s["ttmp9"], w.s["ttmp6"], w.s["ttmp7"] = wg0 // cx, (wg0 % cx) | ((cx - 1) << 12), wg1
    w.s[cid], w.s[argTypeRaw] = 1, 0
    _runEntry(w, lines)
    assert w.exec == M32, "EXEC not restored after the touch"
    got += w.atomics
  return got


@pytest.mark.parametrize("K", [1, 64, 96, 97, 150, 191])
def test_tail_loop_one_k_tile_touched_once(gfx1250_iim, assembler, K):
  """DepthU 96 (not a power of two: no tail folding) has a tail loop: one K-tile also means DepthU < K < 2 * DepthU.
  ENTRY touches K <= DepthU, so the decide on the prologue's path of one K-tile skips it there (K <= DepthU: touched at
  entry) and touches the others: each line of the rule once."""
  lines, asm = _emit(gfx1250_iim, assembler, DepthU=96, LdsPadA=0, LdsPadB=0, LdsBlockSizePerPadA=0,
                     LdsBlockSizePerPadB=0, **_ENTRY)
  assert "_MT128x128x96_" in _name(asm) and "label_TailLoopBeginL" in asm
  one = _decides(lines)["one K-tile"]
  M, N, ldd, addr, wg0, wg1 = 1000, 300, 1024, (1 << 40) + (1 << 36), 7, 1
  sgprs = dict(_args(M, N, K, ldd, addr), **{"WorkGroup0": wg0, "WorkGroup1": wg1, "WorkGroup2": 0, "LoopCounterL": 1})
  got = _entryRun(lines, asm, sgprs, 8, wg0, wg1)
  atEntry = len(got)
  for wave in range(8):
    w = _Wave(asm, sgprs, [wave * 32 + ln for ln in range(32)])
    assert w.run(lines, *one) is None
    assert w.exec == M32, "EXEC not restored after the touch"
    got += w.atomics
  assert bool(atEntry) == (K <= 96)
  assert sorted(a for a, _ in got) == sorted(_rule(M, N, 128, 128, wg0, wg1, ldd, addr))


@pytest.mark.parametrize("seed", range(2))
def test_half_plr_cluster_kernel_with_init_c_iter_wmma(gfx1250_iim, assembler, seed):
  """HalfPLR with clusters and InitCIterWmma=1: no wave-split loop (KernelWriter.clusterBarrierSplitWaveLoop), so every
  wave takes the hooks of its copies of the unroll loop; ENTRY touches K <= DepthU. Each line of the rule once, for n
  = 1 at entry, for n >= 2 at the end of the copy whose decremented counter is min(n - 1, PrefetchGlobalRead)."""
  lines, asm = _emit(gfx1250_iim, assembler, HalfPLR=1, InitCIterWmma=1, **_ENTRY)
  assert "_SNLL1_" in _name(asm) and "_CBWave" not in asm
  init, pgr2 = _init(asm), _decides(lines)["PGR2"]
  hooks = [i for i, l in enumerate(lines) if re.match(r"^s_cmp_eq_u32 s\[sgprLoopCounterL\], s\d+$", l)]
  assert len(hooks) == 3
  rng = random.Random(seed)
  for _ in range(20):
    M, N = rng.choice([128, 200, 1000, 1024 + 7]), rng.choice([1, 100, 128, 300])
    ldd = rng.choice([M, (M + 127) // 128 * 128])
    addr = (rng.randint(1 << 32, 1 << 40) & ~0xff) + rng.choice([0, 0, 64])
    n = rng.choice([1, 2, 3, 4, 7])
    wg0, wg1 = rng.randint(0, (M + 127) // 128 - 1), rng.randint(0, (N + 127) // 128 - 1)
    sgprs = dict(_args(M, N, 64 * n, ldd, addr),
                 **{"WorkGroup0": wg0, "WorkGroup1": wg1, "WorkGroup2": 0, "LoopCounterL": n})
    got = _entryRun(lines, asm, sgprs, 8, wg0, wg1)
    for wave in range(8):
      w = _Wave(asm, sgprs, [wave * 32 + ln for ln in range(32)])
      assert w.run(lines, init, init + 1) is None
      if n >= 2:
        assert w.run(lines, *pgr2) is None
      for itn, c in enumerate(range(n - 1, 0, -1)):
        w.s[w.syms["sgprLoopCounterL"]] = c
        go = w.run(lines, hooks[itn % 3], hooks[itn % 3] + 2)
        if go:
          assert c == min(n - 1, 2), (n, c)
          w.run(lines, *_block(lines, go))
          assert w.exec == M32, "EXEC not restored after the touch"
      got += w.atomics
    assert sorted(a for a, _ in got) == sorted(_rule(M, N, 128, 128, wg0, wg1, ldd, addr)), (M, N, ldd, n, wg0, wg1)


# MT256x384x64 on 4 waves, clusters of 2 x 2, HalfPLR 3, PrefetchGL2 2: 1025 VGPRs with the touches, one past the limit.
_OUT_OF_VGPRS = dict(mi=[16, 16, 32, 1, 1, 8, 12, 2, 2], WorkGroup=[32, 4, 1], DepthU=64, HalfPLR=3, PrefetchGL2=2,
                     ClusterDim=[2, 2], ClusterAIDMapping=-1)


def test_kernel_short_of_registers_fails_and_says_what_to_set(gfx1250_iim, assembler, capsys):
  """A kernel that runs out of registers with the touches fails: its name says that they are in, so it is not generated
  without them. The report names the kernel, what it is short of and the setting that generates it."""
  capsys.readouterr()
  sol, asm = emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, PrefetchGL2Write=1, **_OUT_OF_VGPRS))
  report = [l for l in capsys.readouterr().out.splitlines() if "Failed to generate assembly source code for" in l]
  assert sol["Valid"] and sol["PrefetchGL2Write"] == 1 and not asm and len(report) == 1
  assert "_MT256x384x64_" in report[0] and "_PGLW1_" in report[0]
  assert re.search(r"The kernel is short of 1 VGPR \(it takes 1025, the limit is 1024\); the touches of D lines "
                   r"\(PrefetchGL2Write: 1\) take 2 VGPRs and 4 SGPRs\. Set PrefetchGL2Write: 0 to generate it without "
                   r"them$", report[0]), report[0][-300:]
  lines, asm = _emit(gfx1250_iim, assembler, PrefetchGL2Write=0, **_OUT_OF_VGPRS)
  assert "PGLW" not in _name(asm) and not _atomics(lines)


@pytest.mark.parametrize("value, code, vgprs, hint", [
  (1, 1, 1026, "Set PrefetchGL2Write: 0 to generate it"), (1, 4, 1030, "PrefetchGL2Write: 0 alone is not enough"),
  (1, 8, 1026, None), (1, 1, 1000, None), (0, 1, 1026, None),
])
def test_register_report_of_other_failures(value, code, vgprs, hint):
  """The report says so when leaving the touches out is not enough, and nothing of them for a kernel without them, a
  failure that is not about registers (8: LDS), or one whose registers are under the limits."""
  from types import SimpleNamespace
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly
  writer = SimpleNamespace(
    pglwOn=lambda kernel: kernel["PrefetchGL2Write"] == 1, vgprBudgetPerThread=lambda kernel: 1024,
    states=SimpleNamespace(overflowedResources=code, regCaps={"MaxVgpr": 1024, "MaxSgpr": 106}),
    vgprPool=SimpleNamespace(size=lambda: vgprs), sgprPool=SimpleNamespace(size=lambda: 90))
  report = KernelWriterAssembly.pglwShortOfRegisters(
    writer, {"PrefetchGL2Write": value, "SuppressNoLoadLoop": False, "MacroTile1": 128, "NumThreads": 128})
  assert hint in report if hint else report == ""
