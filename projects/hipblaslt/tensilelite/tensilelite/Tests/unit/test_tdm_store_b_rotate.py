# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""LDSSegmentBRotate with TDMStoreInst. Where the TDM block stages an odd wave's accumulator halves at the columns they
hold (tdmStoreAbsorbsBRotate), endSummation swaps them back only on the GSU>1 pass. Covers the predicate, the staging
and C read-back addresses of both halves on both wave parities, and the emitted kernel. Each check has a mutation
control that must make it fail. CPU-only gfx1250 codegen; no GPU is touched."""

import copy
import re
from types import SimpleNamespace

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Components import TDMStoreInst
from tensilelite.Components.TDMStoreInst import emitTDMStoreLoadCElement, emitTDMStoreStaging, \
  tdmStoreAbsorbsBRotate, tdmStoreLdsBaseRegs

pytestmark = pytest.mark.unit


def _kernel(dest="b", **overrides):
  """The keys tdmStoreAbsorbsBRotate and the staging read, for a kernel whose TDM block stages the B-rotate halves:
  MT256x256 with eight wave tiles along N."""
  problemType = {"DestDataType": DataType(dest), "UseE": False, "Gradient": False, "UseGateResidual": False,
                 "OutputAmaxD": False, "UseBias": 0, "UseScaleAlphaVec": 0, "UseScaleAB": "",
                 "StochasticRounding": False}
  kernel = {"LDSSegmentBRotate": 1, "TDMStoreInst": True, "GlobalSplitUAlgorithm": "MultipleBuffer",
            "GlobalSplitU": 1, "AdaptiveGemmGSUA": 0, "CompactLoopStore": False, "TileProcessingStrategy": "None",
            "WorkAssignment": "StaticGrid", "MacroTile0": 256, "MacroTile1": 256, "MIWaveTile": [8, 8],
            "ProblemType": problemType}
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


_BASE, _TMP = 10, 12
_FOLD = "LDS offset above 64 KiB"
_DS = re.compile(r"(ds_(store|load)\w*)\s+(\S+),\s*(\S+)")
# A VGPR operand as a kernel prints it: v12, or v[524-512] for a VGPR above the s_set_vgpr_msb base.
_V = r"(v\[[^\]]+\]|v\d+)"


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
    m = _DS.match(code)
    if m:
      reg = _vreg(m.group(3) if m.group(2) == "store" else m.group(4))
      offset = re.search(r"offset:(\d+)", code)
      offset = int(offset.group(1)) if offset else 0
      accesses.append((fold[0], fold[1] + offset) if reg == _TMP else (reg, offset))
  return accesses


# bf16 D: the columns from 128 on lie above 64 KiB, so the upper half of the wave tiles needs the fold.
_ELEMENTS = [(i, row, column) for i, (row, column) in enumerate(
  [(0, 0), (255, 31), (0, 127), (7, 128), (255, 159), (0, 255), (3, 64), (9, 200)])]


def _mismatches(kernel, elements=_ELEMENTS):
  """Elements whose staged D or C read-back misses the column their accumulator holds, on either wave parity. The
  setup leaves base + delta in the first base and base - delta in the second on an odd wave, delta 0 on an even one;
  an odd wave's accumulator of column c holds column c + MacroTile1/2 in the lower half, c - MacroTile1/2 above."""
  gwb, mt0, half = _gwb(kernel), kernel["MacroTile0"], kernel["MacroTile1"] // 2
  bpe = gwb.parentWriter.states.bpeCexternalGSU1
  staged = _accesses(emitTDMStoreStaging(gwb, elements))
  loaded = [_accesses(emitTDMStoreLoadCElement(gwb, SimpleNamespace(coordOffset0=row, coordOffset1=column), 20, 0))[0]
            for _, row, column in elements]
  bad = []
  for odd in (0, 1):
    delta = odd * half * mt0 * bpe
    value = {_BASE: 0x40000 + delta, _BASE + 1: 0x40000 - delta}
    for (_, row, column), store, load in zip(elements, staged, loaded):
      holds = column + (odd * half if column < half else -odd * half)
      expected = 0x40000 + (holds * mt0 + row) * bpe
      if value[store[0]] + store[1] != expected or load != store:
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


@pytest.mark.parametrize("mutation", ["half_from_a_quarter", "halves_swapped"])
def test_mutation_controls_of_the_staging_check(gp_gfx1250, monkeypatch, mutation):
  """A wrong half threshold or swapped bases must make _mismatches report elements."""
  from toolchain_test_helpers import use_isa
  use_isa((12, 5, 0), 32)
  if mutation == "half_from_a_quarter":
    monkeypatch.setattr(TDMStoreInst, "_bRotateColumns", lambda kernel: kernel["MacroTile1"] // 4)
  else:
    original = TDMStoreInst._elementBase
    monkeypatch.setattr(TDMStoreInst, "_elementBase",
                        lambda gwb, column: (2 * gwb.tdmStoreLdsBase + 1) - original(gwb, column))
  try:
    bad = _mismatches(_kernel())
  except AssertionError:  # the column range check of the staging fires first
    bad = ["assertion"]
  assert bad != []


# The emitted kernel: F8 TN, MT256x256x256 over 4 waves, eight wave tiles along N at VectorWidthB 4, F8 D, beta on.
_MI = [16, 16, 128, 1, 1, 8, 8, 2, 2]  # [MI_M, MI_N, MI_K, numBlks, Blkm, WaveTile0, WaveTile1, WaveGroup0, WaveGroup1]
_MT0 = _MT1 = 256
_DELTA = _MT1 // 2 * _MT0 * 1


@pytest.fixture(scope="module")
def _gp_module(gfx1250_iim):
  from tensilelite.Common.GlobalParameters import assignGlobalParameters, defaultSolution, globalParameters
  from tensilelite.Common.ValidParameters import validParameters
  saved = [copy.deepcopy(dict(target)) for target in (globalParameters, validParameters, defaultSolution)]
  assignGlobalParameters({}, gfx1250_iim)
  yield
  for target, state in zip((globalParameters, validParameters, defaultSolution), saved):
    target.clear()
    target.update(state)


@pytest.fixture(scope="module")
def kernel_asm(_gp_module, gfx1250_iim, assembler):
  from emit_test_helpers import emit_asm
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

  isa = gfxToIsa("gfx1250")
  problemType = {"OperationType": "GEMM", "DataType": "F8", "DestDataType": "F8", "ComputeDataType": "s",
                 "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False, "UseBeta": True,
                 "Batched": True, "MXBlockA": 0, "MXBlockB": 0}
  params = {
    "ProblemType": problemType, "ISA": isa, "MatrixInstruction": _MI, "WorkGroup": [16, 16, 1],
    "WavefrontSize": 32, "DepthU": 256, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2,
    "PrefetchLocalRead": 1, "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1,
    "GlobalSplitUAlgorithm": "MultipleBuffer", "InnerUnroll": 1, "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
    "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": 4,
    "StoreVectorWidth": -1, "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
    "SourceSwap": True, "ExpandPointerSwap": False, "TDMInst": 3, "TDMIterateMode": -1, "HalfPLR": 1,
    "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": 1, "LDSSegmentBRotate": 1, "TDMStoreInst": True,
    "CompactLoopStore": False, "StreamK": 0, "PrefetchAcrossPersistent": 0, "UseSubtileImpl": False,
    "StoreRemapVectorWidth": 0, "DirectToVgprA": False, "DirectToVgprB": False, "DirectToVgprSparseMetadata": False,
    "WorkGroupMapping": 1, "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
  }
  params.update(matrixInstructionToMIParameters(_MI, isa, params["WavefrontSize"], problemType, params["WorkGroup"],
                                                gfx1250_iim))
  solution, asm = emit_asm(gfx1250_iim, assembler, params)
  assert solution.get("Valid") and asm, "the LDSSegmentBRotate TDMStoreInst kernel did not generate"
  return asm


def _code(line):
  return line.partition("//")[0].strip()


def _swapProblems(asm):
  """The swap block runs for odd waves only when GSU != 1: a GSU compare and a branch to its end, then the parity
  branch to its end, then the 256 swaps of the two accumulator halves."""
  end = re.search(r"^(label_BRotate_Unswap_End\w*):", asm, re.M)
  if not end:
    return ["no swap block"]
  block = asm[asm.rfind("label_Summation_End", 0, end.start()):end.start()].splitlines()
  codes = [_code(line) for line in block]
  gsu = [i for i, line in enumerate(block) if "GSU == 1 ?" in line and _code(line).startswith("s_cmp_eq_u32")]
  skip = [i for i, code in enumerate(codes) if re.fullmatch(r"s_cbranch_scc1\s+" + re.escape(end.group(1)), code)]
  parity = [i for i, code in enumerate(codes) if re.fullmatch(r"s_cbranch_scc0\s+" + re.escape(end.group(1)), code)]
  swaps = [i for i, code in enumerate(codes) if code.startswith("v_swap_b32 ")]
  problems = []
  if not (gsu and skip and gsu[0] < skip[0]):
    problems.append("no GSU == 1 branch past the swaps")
  if not (parity and (not skip or skip[0] < parity[0])):
    problems.append("no parity branch after the GSU branch")
  if len(swaps) != 256 or (parity and swaps and swaps[0] < parity[0]):
    problems.append("%u swaps, or swaps before the branches" % len(swaps))
  return problems


_GSU1_BLOCK = re.compile(r"^label_GW_B(\d)_FD0_VW\d+_GSU1_\w+:", re.M)
_ELEMENT = re.compile(r"(stage D|load C) element \((\d+), (\d+)\)")


def _stagingProblems(asm):
  """Every GSU1 TDM block selects the rotation's bytes on odd waves, writes base - delta to the VGPR after the base
  and base + delta to the base, stages every element of column offset >= MacroTile1/2 from the second base and every
  other from the first, and reads each C element back from the register and offset its D is staged at. No other
  pass selects a rotation."""
  problems, blocks = [], list(_GSU1_BLOCK.finditer(asm))
  if not blocks:
    return ["no GSU1 TDM block"]
  for m in blocks:
    block = asm[m.end():asm.index("tensor_store_from_lds ", m.end())]
    select = re.search(r"s_cselect_b32 (s\d+), (0x[0-9a-f]+|\d+), 0\s*//.*odd wave", block)
    upper = re.search(r"v_sub\w*_u32 %s, %s, (s\d+)\s*//.*upper half" % (_V, _V), block)
    lower = re.search(r"v_add\w*_u32 %s, (s\d+), %s\s*//.*lower half" % (_V, _V), block)
    if not (select and upper and lower):
      problems.append("B%s: no rotation setup" % m.group(1))
      continue
    if int(select.group(2), 0) != _DELTA or upper.group(3) != select.group(1) or lower.group(2) != select.group(1):
      problems.append("B%s: wrong rotation bytes" % m.group(1))
    base = _vreg(lower.group(1))
    if _vreg(upper.group(1)) != base + 1 or _vreg(upper.group(2)) != base or _vreg(lower.group(3)) != base:
      problems.append("B%s: bases not base and base + 1" % m.group(1))
    staged = {}
    for line in block.splitlines():
      element, ds = _ELEMENT.search(line), _DS.match(_code(line))
      if not (element and ds):
        continue
      column = int(element.group(3))
      reg = _vreg(ds.group(3) if ds.group(2) == "store" else ds.group(4))
      offset = re.search(r"offset:(\d+)", line)
      where = (reg, int(offset.group(1)) if offset else 0)
      if element.group(1) == "stage D":
        staged[(element.group(2), element.group(3))] = where
        if reg != base + (column >= _MT1 // 2):
          problems.append("B%s: column %u staged from v%u" % (m.group(1), column, reg))
      elif staged.get((element.group(2), element.group(3)), where) != where:
        problems.append("B%s: C of column %u read elsewhere" % (m.group(1), column))
  if len(re.findall(r"s_cselect_b32 s\d+, \S+, 0\s*//.*odd wave", asm)) != len(blocks):
    problems.append("a rotation select outside the GSU1 TDM blocks")
  return problems


def test_kernel_swaps_only_on_the_gsu_gt1_pass(kernel_asm):
  assert _swapProblems(kernel_asm) == []


def test_kernel_stages_the_halves_at_their_columns(kernel_asm):
  assert _stagingProblems(kernel_asm) == []


def test_mutation_controls_of_the_kernel_checks(kernel_asm):
  """Removing the GSU branch, or staging an upper-half element from the first base, or changing the rotation's bytes,
  must each make its check fail."""
  end = re.search(r"^(label_BRotate_Unswap_End\w*):", kernel_asm, re.M).group(1)
  assert _swapProblems(re.sub(r"s_cbranch_scc1\s+%s" % re.escape(end), "s_nop 0", kernel_asm, count=1)) != []
  upper = re.search(r"v_sub\w*_u32 %s, %s, s\d+\s*//.*upper half" % (_V, _V), kernel_asm)
  first, second = upper.group(2), upper.group(1)
  line = re.search(r"^.*ds_store\w* %s,.*stage D element.*$" % re.escape(second), kernel_asm, re.M).group(0)
  assert _stagingProblems(kernel_asm.replace(line, line.replace(second + ",", first + ",", 1), 1)) != []
  assert _stagingProblems(re.sub(r"(s_cselect_b32 s\d+, )(0x[0-9a-f]+)(, 0\s*//.*odd wave)", r"\g<1>0x4000\3",
                                 kernel_asm, count=1)) != []
