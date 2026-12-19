# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""LDSSegmentBRotate with TDMStoreInst. Where the TDM block stages the segments of an odd wave's accumulators at the
columns they hold (tdmStoreAbsorbsBRotate), endSummation swaps them back only on the GSU>1 pass. Covers the predicate,
the staging and C read-back addresses of every segment on both wave parities, for an even vIdx count (two halves) and
for odd counts (a middle vIdx group that holds its own columns), also at a padded column pitch, and two emitted
kernels. Each check has a mutation control that must make it fail. CPU-only gfx1250 codegen; no GPU is touched."""

import re
from types import SimpleNamespace

import pytest

from tdm_store_b_rotate_checks import BRotateChecks, BLOCK, DS, ELEMENT, VGPR
from tensilelite.Common.DataType import DataType
from tensilelite.Components import TDMStoreInst
from tensilelite.Components.TDMStoreInst import emitTDMStoreLoadCElement, emitTDMStoreStaging, \
  tdmStoreAbsorbsBRotate, tdmStoreLdsBaseRegs

pytestmark = pytest.mark.unit


def _kernel(dest="b", **overrides):
  """The keys tdmStoreAbsorbsBRotate and the staging read, for a kernel whose TDM block stages the B-rotate segments:
  MT256x256 with eight wave tiles along N, two vIdx groups of four at MIWaveGroup [2,2]."""
  problemType = {"DestDataType": DataType(dest), "UseE": False, "Gradient": False, "UseGateResidual": False,
                 "OutputAmaxD": False, "UseBias": 0, "UseScaleAlphaVec": 0, "UseScaleAB": "",
                 "StochasticRounding": False}
  kernel = {"LDSSegmentBRotate": 1, "TDMStoreInst": True, "GlobalSplitUAlgorithm": "MultipleBuffer",
            "GlobalSplitU": 1, "AdaptiveGemmGSUA": 0, "CompactLoopStore": False, "TileProcessingStrategy": "None",
            "WorkAssignment": "StaticGrid", "MacroTile0": 256, "MacroTile1": 256, "MIWaveTile": [8, 8],
            "MIWaveGroup": [2, 2], "VectorWidthB": 4, "ProblemType": problemType}
  for key, value in overrides.items():
    (problemType if key in problemType else kernel)[key] = value
  return kernel


@pytest.mark.parametrize("gsu", [1, -1])
def test_tdm_single_store_absorbs_the_rotation(gsu):
  kernel = _kernel(GlobalSplitU=gsu)
  assert tdmStoreAbsorbsBRotate(kernel)
  assert tdmStoreLdsBaseRegs(kernel) == 2


@pytest.mark.parametrize("overrides", [
  {"LDSSegmentBRotate": 0}, {"TDMStoreInst": False},
  {"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel"}, {"GlobalSplitUAlgorithm": "SingleBuffer"},
  {"GlobalSplitU": 0}, {"AdaptiveGemmGSUA": 1}, {"CompactLoopStore": True},
  {"TileProcessingStrategy": "DataParallel"},
  {"UseE": True}, {"OutputAmaxD": True}, {"UseBias": 1}, {"UseScaleAlphaVec": 1}, {"UseScaleAB": "Vector"},
  {"StochasticRounding": True},
])
def test_other_kernels_keep_the_swap(overrides):
  """Each case changes one key of a kernel that absorbs the rotation, so each is the mutation control of one term."""
  kernel = _kernel(**overrides)
  assert not tdmStoreAbsorbsBRotate(kernel)
  assert tdmStoreLdsBaseRegs(kernel) == 1


_BASE, _TMP = 10, 13  # tmpVgpr past the third staging base
_FOLD = "LDS offset above 64 KiB"


def _vreg(operand):
  """The VGPR index of a printed operand: v12 -> 12, v[524-512] -> 524."""
  return int(re.match(r"v\[?(\d+)", operand).group(1))


def _gwb(kernel):
  states = SimpleNamespace(bpeCexternalGSU1=int(kernel["ProblemType"]["DestDataType"].numBytes()), bpr=4,
                           c=SimpleNamespace(startVgprValu=0), memTokenLdsBuffer0=0, memTokenEpilogue=0)
  return SimpleNamespace(parentWriter=SimpleNamespace(states=states), gwvw=1, tdmStoreLdsBase=_BASE, tmpVgpr=_TMP,
                         kernel=kernel)


def _accesses(module):
  """(base VGPR, byte offset from it) of every DS access of an emitted module, a fold in tmpVgpr resolved to the base
  it was added to."""
  fold, accesses = None, []
  for line in str(module).splitlines():
    code = line.partition("//")[0].strip()
    if _FOLD in line:
      dst, high, src = [operand.strip() for operand in code.split(None, 1)[1].split(",")]
      assert _vreg(dst) == _TMP, line
      fold = (_vreg(src), int(high, 16))
      continue
    m = DS.match(code)
    if m:
      reg = _vreg(m.group(3) if m.group(2) == "store" else m.group(4))
      offset = re.search(r"offset:(\d+)", code)
      offset = int(offset.group(1)) if offset else 0
      accesses.append((fold[0], fold[1] + offset) if reg == _TMP else (reg, offset))
  return accesses


# bf16 D: the columns from 128 on lie above 64 KiB, so the upper half of the wave tiles needs the fold.
_ELEMENTS = [(i, row, column) for i, (row, column) in enumerate(
  [(0, 0), (255, 31), (0, 127), (7, 128), (255, 159), (0, 255), (3, 64), (9, 200)])]


def _pitch(kernel):
  """The column pitch of the staged tile in elements, MacroTile0 plus the pad rows, worked out here rather than taken
  from TDMStoreInst so that a wrong pitch there shows up as a mismatch."""
  return kernel["MacroTile0"] + kernel.get("_TDMStoreLdsPad", 0)


def _holds(kernel, column):
  """The column an odd wave's accumulator of column offset `column` holds, worked out here from the rotation of its B
  reads rather than taken from TDMStoreInst. Of nV vIdx groups, each MacroTile1 / nV columns wide, group v holds group
  v + nV/2 mod nV for an even nV; for an odd nV >= 3 at MIWaveGroup [2,2], with h = nV // 2, group v + h + 1 below the
  middle group h, v - h - 1 above it, and its own in the middle, as the B local reads of the odd waves are rotated."""
  nV = kernel["MIWaveTile"][1] // kernel["VectorWidthB"]
  groupColumns = kernel["MacroTile1"] // nV
  v, h = column // groupColumns, nV // 2
  if nV % 2 == 0:
    held = (v + h) % nV
  else:
    assert nV >= 3 and list(kernel["MIWaveGroup"]) == [2, 2]
    held = v if v == h else (v + h + 1 if v < h else v - h - 1)
  return column + (held - v) * groupColumns


def _mismatches(kernel, elements=_ELEMENTS):
  """Elements whose staged D or C read-back misses the column their accumulator holds, on either wave parity. The
  setup leaves base + delta in the first base, base - delta in the second and base in the third on an odd wave, delta
  being the columns from the first vIdx group to the group it holds, and delta 0 on an even one. Columns lie
  _pitch(kernel) elements apart."""
  gwb, pitch = _gwb(kernel), _pitch(kernel)
  bpe = gwb.parentWriter.states.bpeCexternalGSU1
  staged = _accesses(emitTDMStoreStaging(gwb, elements))
  loaded = [_accesses(emitTDMStoreLoadCElement(gwb, SimpleNamespace(coordOffset0=row, coordOffset1=column), 20, 0))[0]
            for _, row, column in elements]
  bad = []
  for odd in (0, 1):
    delta = odd * _holds(kernel, 0) * pitch * bpe
    value = {_BASE: 0x40000 + delta, _BASE + 1: 0x40000 - delta, _BASE + 2: 0x40000}
    for (_, row, column), store, load in zip(elements, staged, loaded):
      holds = _holds(kernel, column) if odd else column
      expected = 0x40000 + (holds * pitch + row) * bpe
      if store[0] not in value or value[store[0]] + store[1] != expected or load != store:
        bad.append((odd, row, column))
  return bad


def test_staging_and_read_back_follow_the_rotation(gp_gfx1250):
  from toolchain_test_helpers import use_isa
  use_isa((12, 5, 0), 32)
  assert _mismatches(_kernel()) == []
  assert {reg for reg, _ in _accesses(emitTDMStoreStaging(_gwb(_kernel()), _ELEMENTS))} == {_BASE, _BASE + 1}


def test_other_kernels_stage_from_one_base(gp_gfx1250):
  from toolchain_test_helpers import use_isa
  use_isa((12, 5, 0), 32)
  kernel = _kernel(LDSSegmentBRotate=0)
  assert {reg for reg, _ in _accesses(emitTDMStoreStaging(_gwb(kernel), _ELEMENTS))} == {_BASE}


@pytest.mark.parametrize("mutation", ["segment_from_a_quarter", "halves_swapped"])
def test_mutation_controls_of_the_staging_check(gp_gfx1250, monkeypatch, mutation):
  """A wrong segment threshold or swapped bases must make _mismatches report elements."""
  from toolchain_test_helpers import use_isa
  use_isa((12, 5, 0), 32)
  if mutation == "segment_from_a_quarter":
    monkeypatch.setattr(TDMStoreInst, "_bRotateSegment",
                        lambda kernel, column: int(column >= kernel["MacroTile1"] // 4))
  else:
    original = TDMStoreInst._elementBase
    monkeypatch.setattr(TDMStoreInst, "_elementBase",
                        lambda gwb, column: (2 * gwb.tdmStoreLdsBase + 1) - original(gwb, column))
  assert _mismatches(_kernel()) != []


def test_padded_staging_uses_the_pitch(gp_gfx1250):
  """With pad rows in the staged tile (_TDMStoreLdsPad 4 with bf16 D, a pitch of MacroTile0 + 4 elements), both halves
  on both wave parities stage D and read C back at the padded pitch. On an odd wave each base is displaced from the
  original base by half the columns at that pitch, in opposite directions."""
  from toolchain_test_helpers import use_isa
  use_isa((12, 5, 0), 32)
  kernel = _kernel(_TDMStoreLdsPad=4)
  gwb = _gwb(kernel)
  assert _pitch(kernel) == kernel["MacroTile0"] + 4
  assert _mismatches(kernel) == []
  delta = kernel["MacroTile1"] // 2 * _pitch(kernel) * gwb.parentWriter.states.bpeCexternalGSU1
  assert TDMStoreInst._stagedOffset(gwb, 0, TDMStoreInst._bRotateColumns(kernel)) == delta
  assert _accesses(emitTDMStoreStaging(gwb, _ELEMENTS)) != _accesses(emitTDMStoreStaging(_gwb(_kernel()), _ELEMENTS))


def test_mutation_control_of_the_padded_staging_check(gp_gfx1250, monkeypatch):
  """Staged offsets at a MacroTile0 column pitch, as before the pad rows existed, must make the padded check fail."""
  from toolchain_test_helpers import use_isa
  use_isa((12, 5, 0), 32)
  def mt0Offset(gwb, coordOffset0, coordOffset1):
    return (coordOffset1 * gwb.kernel["MacroTile0"] + coordOffset0) * gwb.parentWriter.states.bpeCexternalGSU1
  monkeypatch.setattr(TDMStoreInst, "_stagedOffset", mt0Offset)
  kernel = _kernel(_TDMStoreLdsPad=4)
  gwb = _gwb(kernel)
  assert _mismatches(kernel) != []
  delta = kernel["MacroTile1"] // 2 * _pitch(kernel) * gwb.parentWriter.states.bpeCexternalGSU1
  assert TDMStoreInst._stagedOffset(gwb, 0, TDMStoreInst._bRotateColumns(kernel)) != delta


# Odd vIdx counts at MIWaveGroup [2,2]: MIWaveTile[1] / VectorWidthB 3 (MT1 192, vIdx groups of 64 columns) and 5 (MT1
# 320, groups of 64 columns: the middle group, columns 128 to 191, lies above 64 KiB with bf16 D and needs the fold).
_ODD = {3: {"MacroTile1": 192, "MIWaveTile": [8, 6], "VectorWidthB": 2},
        5: {"MacroTile1": 320, "MIWaveTile": [8, 10], "VectorWidthB": 2}}


def _oddElements(kernel):
  """The first and last column of every vIdx group, at rows across the tile."""
  groups = kernel["MIWaveTile"][1] // kernel["VectorWidthB"]
  groupColumns = kernel["MacroTile1"] // groups
  columns = [c for g in range(groups) for c in (g * groupColumns, (g + 1) * groupColumns - 1)]
  return [(i, (0, 255, 7, 128)[i % 4], column) for i, column in enumerate(columns)]


@pytest.mark.parametrize("pad", [0, 4])
@pytest.mark.parametrize("vidx", [3, 5])
def test_odd_vidx_staging_and_read_back_follow_the_rotation(gp_gfx1250, vidx, pad):
  """With an odd vIdx count every vIdx group of both wave parities stages D and reads C back at the column its
  accumulator holds, the first and last groups from the two outer bases and the middle group from the third, also at
  a padded pitch; the odd-wave delta is the columns from the first group to the group it holds, at that pitch."""
  from toolchain_test_helpers import use_isa
  use_isa((12, 5, 0), 32)
  kernel = _kernel(_TDMStoreLdsPad=pad, **_ODD[vidx])
  gwb, elements = _gwb(kernel), _oddElements(kernel)
  assert tdmStoreLdsBaseRegs(kernel) == 3
  assert _mismatches(kernel, elements) == []
  assert {reg for reg, _ in _accesses(emitTDMStoreStaging(gwb, elements))} == {_BASE, _BASE + 1, _BASE + 2}
  delta = _holds(kernel, 0) * _pitch(kernel) * gwb.parentWriter.states.bpeCexternalGSU1
  assert TDMStoreInst._stagedOffset(gwb, 0, TDMStoreInst._bRotateColumns(kernel)) == delta


@pytest.mark.parametrize("mutation", ["middle_shifted", "upper_sign"])
def test_mutation_controls_of_the_odd_vidx_staging_check(gp_gfx1250, monkeypatch, mutation):
  """Staging the middle vIdx group from the first base (a middle-group shift), or the upper segment from base + delta
  (a sign error of an outer segment), must make the odd-vIdx check fail."""
  from toolchain_test_helpers import use_isa
  use_isa((12, 5, 0), 32)
  original = TDMStoreInst._bRotateSegment
  wrong = {"middle_shifted": {2: 0}, "upper_sign": {1: 0}}[mutation]
  monkeypatch.setattr(TDMStoreInst, "_bRotateSegment",
                      lambda kernel, column: wrong.get(original(kernel, column), original(kernel, column)))
  kernel = _kernel(**_ODD[5])
  assert _mismatches(kernel, _oddElements(kernel)) != []


# The emitted kernels: F8 TN over 4 waves with F8 D and beta on: MT256x256x256 with eight wave tiles along N at
# VectorWidthB 4 (an even vIdx count, 2), and MT256x192x256 with six at VectorWidthB 2 (an odd count, 3).
_MI = [16, 16, 128, 1, 1, 8, 8, 2, 2]  # [MI_M, MI_N, MI_K, numBlks, Blkm, WaveTile0, WaveTile1, WaveGroup0, WaveGroup1]
_MI_ODD = [16, 16, 128, 1, 1, 8, 6, 2, 2]
_EVEN_CHECKS = BRotateChecks(256, 256, 2, pad=0, width=8)
_ODD_CHECKS = BRotateChecks(256, 192, 3, pad=0, width=8)


def _emit(gfx1250_iim, assembler, mi, vectorWidthB, checks):
  from unittest.mock import patch
  from emit_test_helpers import emit_asm
  from rocisa.register import RegisterPool
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly
  from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

  isa = gfxToIsa("gfx1250")
  problemType = {"OperationType": "GEMM", "DataType": "F8", "DestDataType": "F8", "ComputeDataType": "s",
                 "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False, "UseBeta": True,
                 "Batched": True, "MXBlockA": 0, "MXBlockB": 0}
  params = {
    "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi, "WorkGroup": [16, 16, 1],
    "WavefrontSize": 32, "DepthU": 256, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2,
    "PrefetchLocalRead": 1, "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1,
    "GlobalSplitUAlgorithm": "MultipleBuffer", "InnerUnroll": 1, "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
    "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0, "VectorWidthA": -1,
    "VectorWidthB": vectorWidthB, "StoreVectorWidth": -1, "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1,
    "LocalReadVectorWidth": -1, "SourceSwap": True, "ExpandPointerSwap": False, "TDMInst": 3, "TDMIterateMode": -1,
    "HalfPLR": 1, "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": 1, "LDSSegmentBRotate": 1,
    "TDMStoreInst": True, "CompactLoopStore": False, "StreamK": 0, "PrefetchAcrossPersistent": 0,
    "UseSubtileImpl": False, "StoreRemapVectorWidth": 0, "DirectToVgprA": False, "DirectToVgprB": False,
    "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1, "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
  }
  params.update(matrixInstructionToMIParameters(mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"],
                                                gfx1250_iim))
  # Inspect the live allocation at the batch boundary. Seeing two or three
  # addresses in the assembly does not mean the pool reserved all of them.
  batch = KernelWriterAssembly.globalWriteElementBatch
  allocations = []

  def observe(writer, *args, **kwargs):
    base = kwargs.get("tdmStoreLdsBase")
    if base is not None:
      live = [i for i, reg in enumerate(writer.vgprPool.getPool())
              if reg.status == RegisterPool.Status.InUse and reg.tag == "tdmStoreLdsBase"]
      allocations.append((base, live))
    return batch(writer, *args, **kwargs)

  with patch.object(KernelWriterAssembly, "globalWriteElementBatch", observe):
    solution, asm = emit_asm(gfx1250_iim, assembler, params)
  assert solution.get("Valid") and asm, "the LDSSegmentBRotate TDMStoreInst kernel %s did not generate" % mi
  assert allocations
  for base, live in allocations:
    assert live == list(range(base, base + len(checks.segments)))
  return asm


@pytest.fixture(scope="module")
def kernel_asm(gp_gfx1250, gfx1250_iim, assembler):
  return _emit(gfx1250_iim, assembler, _MI, 4, _EVEN_CHECKS)


@pytest.fixture(scope="module")
def odd_kernel_asm(gp_gfx1250, gfx1250_iim, assembler):
  return _emit(gfx1250_iim, assembler, _MI_ODD, 2, _ODD_CHECKS)


def _change(text, pattern, replacement):
  changed, count = re.subn(pattern, replacement, text, count=1)
  assert count and changed != text, pattern
  return changed


def _checkKernelMutations(asm, checks):
  """Alter instructions without changing their comments. Test each change independently."""
  end = re.search(r"^(label_BRotate_Unswap_End\w*):", asm, re.M)
  start = max(0, asm.rfind("\nlabel_", 0, end.start()))
  swaps = asm[start:end.start()]
  for bad in (_change(swaps, r"(s_cmp_eq_u32\s+s\d+, )1\b", r"\g<1>2"),
              _change(swaps, r"s_cbranch_scc1\s+" + end.group(1), "s_nop 0"),
              _change(swaps, r"s_cbranch_scc0\s+" + end.group(1), "s_nop 0"),
              _change(swaps, r"(v_swap_b32\s+\S+, v\[vgprValuC\+)(\d+)", lambda m: m[1] + str(int(m[2]) + 1))):
    assert checks.swapProblems(asm[:start] + bad + asm[end.start():])

  start = next(m.end() for m in BLOCK.finditer(asm) if m.group(1) == "1")
  end = asm.index("tensor_store_from_lds ", start)
  block = asm[start:end]
  sgpr = re.search(r"v_readfirstlane_b32\s+(s\d+), v\[vgprSerial", block).group(1)
  for bad in (_change(block, rf"(s_lshr_b32\s+{sgpr}, {sgpr}, )(?:0x)?5\b", r"\g<1>6"),
              _change(block, rf"(s_bitcmp1_b32\s+{sgpr}, )0\b", r"\g<1>1"),
              _change(block, rf"(s_cselect_b32\s+{sgpr}, )(0x[0-9a-f]+|\d+)", r"\g<1>0")):
    assert checks.stagingProblems(asm[:start] + bad + asm[end:])

  # These two direct fixtures fit without folds. Use another segment's actual
  # address as the wrong operand, even if the two beta paths use different VGPRs.
  bases = {}
  for line in block.splitlines():
    element = ELEMENT.search(line)
    if element and element.group(1) == "stage D":
      bases[checks.segment(int(element.group(3)))] = DS.match(line.strip()).group(3)
  if 2 in checks.segments:
    copyBase = rf"v_mov_b32\s+{re.escape(bases[2])}, {re.escape(bases[0])}"
    assert checks.stagingProblems(asm[:start] + _change(block, copyBase, "s_nop 0") + asm[end:])
  for target in checks.segments:
    load = next(line for line in block.splitlines() if "load C element" in line and "offset:" in line.partition("//")[0]
                and checks.segment(int(ELEMENT.search(line).group(3))) == target)
    tag = ELEMENT.search(load).group().replace("load C", "stage D")
    store = next(line for line in block.splitlines() if tag in line)
    other = bases[1 if target == 0 else 0]
    wrongBase = re.sub(r"(ds_load\w*\s+\S+,\s*)%s" % VGPR, r"\g<1>" + other, load, count=1)
    wrongOffset = re.sub(r"offset:(\d+)", lambda m: "offset:%u" % (int(m.group(1)) + 1), load, count=1)
    wrongStore = store.replace(bases[target] + ",", other + ",", 1)
    noStore = block.replace(store, "", 1)
    for bad in (block.replace(load, wrongBase, 1), block.replace(load, wrongOffset, 1), block.replace(load, "", 1),
                block.replace(store, wrongStore, 1), noStore, noStore.replace(load, "", 1),
                block.replace(load, load + "\n" + load, 1),
                block.replace(store, store + "\n" + store, 1)):
      assert bad != block
      assert checks.stagingProblems(asm[:start] + bad + asm[end:]) != []


def test_kernel_swaps_only_on_the_gsu_gt1_pass(kernel_asm):
  assert _EVEN_CHECKS.swapProblems(kernel_asm) == []


def test_kernel_stages_the_halves_at_their_columns(kernel_asm):
  assert _EVEN_CHECKS.stagingProblems(kernel_asm) == []


def test_mutation_controls_of_the_kernel_checks(kernel_asm):
  _checkKernelMutations(kernel_asm, _EVEN_CHECKS)


def test_odd_vidx_kernel_swaps_only_on_the_gsu_gt1_pass(odd_kernel_asm):
  """With three vIdx groups of two wave tiles the swap back exchanges the first and last groups and leaves the middle
  one: tiles 0 and 1 with 4 and 5, 2 x 8 x 8 swaps behind the GSU and parity branches."""
  assert _ODD_CHECKS.swapProblems(odd_kernel_asm) == []


def test_odd_vidx_kernel_stages_the_segments_at_their_columns(odd_kernel_asm):
  assert _ODD_CHECKS.stagingProblems(odd_kernel_asm) == []


def test_mutation_controls_of_the_odd_vidx_kernel_checks(odd_kernel_asm):
  _checkKernelMutations(odd_kernel_asm, _ODD_CHECKS)
