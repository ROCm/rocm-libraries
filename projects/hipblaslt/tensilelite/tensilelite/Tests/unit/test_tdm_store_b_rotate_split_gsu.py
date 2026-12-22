# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""LDSSegmentBRotate with TDMStoreInst under the debug SplitGSU setting. With SplitGSU the store emits no separate
rotation-aware pass for GSU == 1: every tile leaves through the MultipleBuffer buffer stores, so endSummation keeps the
swap for GSU == 1 and no TDM block stages the rotated column segments. SplitGSU is set on Solution, on the writer's
DebugConfig and on the kernel source processing, as a SplitGSU build sets it, for a static GSU of 1 and a dynamic one
(-1). The same kernels without SplitGSU are the positive controls: one branch below the swaps sends GSU == 1 past the
MultipleBuffer stores to a TDM arm whose two beta blocks stage the segments. A narrow kernel with OptNLL, whose copy has
no GSU branch, keeps the swap there. The checks read the instructions without comments, so a GSU branch elsewhere in
the kernel does not count as a store dispatch. CPU-only gfx1250 codegen; no GPU is touched."""

import re
import shutil

import pytest

from tdm_store_b_rotate_checks import BRotateChecks

pytestmark = pytest.mark.unit

# F8 TN, MT256x256x256 over 4 waves, eight wave tiles along N at VectorWidthB 4 (an even vIdx count), F8 D, beta on.
_MI = [16, 16, 128, 1, 1, 8, 8, 2, 2]  # [MI_M, MI_N, MI_K, numBlks, Blkm, WaveTile0, WaveTile1, WaveGroup0, WaveGroup1]
_SWAPS = 4 * 8 * 8  # four exchanged wave tiles along N, eight along M, eight accumulators each
# One wave tile along M; HalfPLR 0 and shadow init on, so the kernel keeps an OptNLL copy next to the ordinary epilogue.
_NARROW = dict(mi=[16, 16, 128, 1, 1, 1, 8, 2, 2], HalfPLR=0, ForceDisableShadowInit=False)
# Below the swaps: GSU1 swap skip, GSU1 TDM store dispatches, TDM stores, buffer stores, TDM blocks that shift staging.
_STAGED = dict(skip=True, dispatches=1, tdm=2, buffered=True, shifted=2)
_SWAPPED = dict(skip=False, dispatches=0, tdm=0, buffered=True, shifted=0)
_OPTNLL = dict(skip=False, dispatches=0, tdm=1, buffered=False, shifted=0)


def _params(isaInfoMap, gsu, mi=None, **overrides):
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

  mi = mi or _MI
  isa = gfxToIsa("gfx1250")
  problemType = {"OperationType": "GEMM", "DataType": "F8", "DestDataType": "F8", "ComputeDataType": "s",
                 "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False, "UseBeta": True,
                 "Batched": True, "MXBlockA": 0, "MXBlockB": 0}
  params = {
    "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi, "WorkGroup": [16, 16, 1],
    "WavefrontSize": 32, "DepthU": 256, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2,
    "PrefetchLocalRead": 1, "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": gsu,
    "GlobalSplitUAlgorithm": "MultipleBuffer", "InnerUnroll": 1, "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
    "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": 4,
    "StoreVectorWidth": -1, "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
    "SourceSwap": True, "ExpandPointerSwap": False, "TDMInst": 3, "TDMIterateMode": -1, "HalfPLR": 1,
    "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": 1, "LDSSegmentBRotate": 1, "TDMStoreInst": True,
    "CompactLoopStore": False, "StreamK": 0, "PrefetchAcrossPersistent": 0, "UseSubtileImpl": False,
    "StoreRemapVectorWidth": 0, "DirectToVgprA": False, "DirectToVgprB": False, "DirectToVgprSparseMetadata": False,
    "WorkGroupMapping": 1, "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
  }
  params.update(overrides)
  params.update(matrixInstructionToMIParameters(mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"],
                                                isaInfoMap))
  return params


def _emit(isaInfoMap, assembler, gsu, splitGSU, **overrides):
  """The assembly of the kernel, with splitGSU on Solution, on the writer's DebugConfig and on processKernelSource."""
  import rocisa
  from tensilelite.Common.Types import DebugConfig
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly
  from tensilelite.SolutionStructs.Naming import getKernelFileBase
  from tensilelite.SolutionStructs.Solution import Solution
  from tensilelite.create_library.run import generateKernelObjectsFromSolutions, processKernelSource
  from rocisa_test_state import preserve_rocisa_kernel_state

  solution = Solution(_params(isaInfoMap, gsu, **overrides), splitGSU, True, False, assembler, isaInfoMap)
  if not solution.get("Valid"):
    pytest.fail("the LDSSegmentBRotate TDMStoreInst solution was rejected")
  pieces = []
  with preserve_rocisa_kernel_state():
    writer = KernelWriterAssembly(assembler, DebugConfig()._replace(splitGSU=splitGSU))
    for kernel in generateKernelObjectsFromSolutions([solution]):
      ri = rocisa.rocIsa.getInstance()
      ri.init(tuple(kernel["ISA"]), shutil.which("amdclang++") or "/usr/bin/amdclang++")
      ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
      kernel.duplicate = False
      kernel["BaseName"] = getKernelFileBase(splitGSU, kernel)
      result = processKernelSource(writer, ri.getData(), ri.getOutputOptions(), splitGSU, kernel)
      if result.err != 0:
        pytest.fail("kernel codegen failed (err=%s)" % result.err)
      src = result.src
      pieces.append(src.decode(errors="replace") if isinstance(src, (bytes, bytearray)) else (src or ""))
  if not pieces:
    pytest.fail("no kernels generated for the LDSSegmentBRotate TDMStoreInst solution")
  return "\n".join(pieces)


def _code(line):
  return line.partition("//")[0].strip()


def _region(asm, optNll=False):
  """The epilogue from the end of a summation: the ordinary one to the end of the kernel, or the OptNLL copy up to the
  end of that copy."""
  if optNll:
    start, stop = (re.search(p, asm, re.M) for p in (r"^label_Summation_End_OptNLL:", r"^label_OptNLL_End:"))
    return asm[start.start():stop.start()] if start and stop and start.start() < stop.start() else ""
  start = re.search(r"^label_Summation_End(?!_OptNLL)\w*:", asm, re.M)
  return asm[start.start():] if start else ""


def _dispatches(codes):
  """The GSU1 TDM store dispatches in instructions without comments: an s_cbranch_scc1 to a label defined once below
  it, whose fall-through writes the MultipleBuffer partials with buffer stores and leaves with an unconditional jump,
  and whose target holds the TDM stores and no buffer store."""
  defs = {}
  for i, code in enumerate(codes):
    if re.fullmatch(r"[.$\w]+:", code):
      defs.setdefault(code[:-1], []).append(i)

  def has(seq, op):
    return any(code.startswith(op) for code in seq)

  found = []
  for i, code in enumerate(codes):
    branch = re.fullmatch(r"s_cbranch_scc1\s+([.$\w]+)", code)
    where = defs.get(branch[1], []) if branch else []
    if len(where) != 1 or where[0] < i:
      continue
    fall = [c for c in codes[i + 1:where[0]] if c and not c.endswith(":")]
    taken = codes[where[0] + 1:]
    if (has(fall, "buffer_store") and not has(fall, "tensor_store_from_lds")
        and re.match(r"s_(?:branch|setpc_b64)\b", fall[-1])
        and has(taken, "tensor_store_from_lds") and not has(taken, "buffer_store")):
      found.append(i)
  return found


def _problems(region, skip, dispatches, tdm, buffered, shifted, swaps=_SWAPS):
  """The differences of an epilogue from the expected form: whether endSummation skips the swap for GSU == 1, how many
  GSU1 TDM store dispatches and TDM stores follow the swaps, whether buffer stores write MultipleBuffer partials, and
  how many TDM blocks select the odd-wave staging bases. Every swap sits behind the parity branch."""
  end = re.search(r"^(label_BRotate_Unswap_End\w*):", region, re.M)
  if not end:
    return ["no B-rotate swap block"]
  lines = region[:end.start()].splitlines()
  codes = [_code(line) for line in lines]
  target = re.escape(end[1])
  gsuCompare = any("GSU == 1 ?" in line and _code(line).startswith("s_cmp_eq_u32") for line in lines)
  skipBranch = [i for i, code in enumerate(codes) if re.fullmatch(r"s_cbranch_scc1\s+" + target, code)]
  parity = [i for i, code in enumerate(codes) if re.fullmatch(r"s_cbranch_scc0\s+" + target, code)]
  swapped = [i for i, code in enumerate(codes) if code.startswith("v_swap_b32 ")]
  tail = region[end.end():]
  store = [_code(line) for line in tail.splitlines()]
  found = len(_dispatches(store))
  tdmStores = sum(code.startswith("tensor_store_from_lds") for code in store)
  bufferStores = sum(code.startswith("buffer_store") for code in store)
  selects = len(re.findall(r"^\s*s_cselect_b32 s\d+, \S+, 0\s*//.*odd wave", tail, re.M))
  bases = len(re.findall(r"^\s*v_(?:add|sub)(?:_nc)?_u32 .*//.*(?:upper|lower) segment", tail, re.M))
  problems = []
  if gsuCompare != skip or bool(skipBranch) != skip:
    problems.append("swap skipped for GSU == 1: %s, expected %s" % (bool(skipBranch), skip))
  if not parity or len(swapped) != swaps or swapped[0] < parity[0]:
    problems.append("%u swaps behind the parity branch, expected %u" % (len(swapped), swaps))
  if found != dispatches:
    problems.append("GSU1 TDM store dispatches: %u, expected %u" % (found, dispatches))
  if tdmStores != tdm or bool(bufferStores) != buffered:
    problems.append("%u TDM stores and %u buffer stores, expected %u and %s" %
                    (tdmStores, bufferStores, tdm, "some" if buffered else "none"))
  if selects != shifted or bases != 2 * shifted:
    problems.append("%u odd-wave selects and %u segment bases, expected %u and %u" % (selects, bases, shifted,
                                                                                     2 * shifted))
  return problems


@pytest.fixture(scope="module")
def asm(gp_gfx1250, gfx1250_iim, assembler):
  cache = {}

  def get(gsu, splitGSU, **overrides):
    key = (gsu, splitGSU, repr(sorted(overrides.items())))
    if key not in cache:
      cache[key] = _emit(gfx1250_iim, assembler, gsu, splitGSU, **overrides)
    return cache[key]

  return get


@pytest.mark.parametrize("gsu", [1, -1])
def test_split_gsu_keeps_the_swap_and_the_buffer_stores(asm, gsu):
  assert _problems(_region(asm(gsu, True)), **_SWAPPED) == []


@pytest.mark.parametrize("gsu", [1, -1])
def test_without_split_gsu_the_gsu1_arm_stages_the_segments(asm, gsu):
  assert _problems(_region(asm(gsu, False)), **_STAGED) == []


# Without MX scales TDMFuse 1 gives A and B a descriptor set of their own; GSU -1 is the dynamic MultipleBuffer case.
_FUSED = dict(TDMFuse=1, UseLoopModel=False, ClusterDim=[1, 1])


def test_tdm_fuse_1_keeps_a_and_b_apart_and_stages_the_gsu1_arm(asm, gfx1250_iim, assembler):
  """TDMFuse 1 with a dynamic GSU, without the debug SplitGSU setting: A and B load through separate descriptor sets on
  every wave, the GSU1 arm skips the swap and stages C and D through the rotated segments, and the MultipleBuffer arm
  keeps the swap behind the parity branch."""
  from tensilelite.Components.TDMFuse import tdmPairOnEveryWave, tdmSeparateABDescriptors
  from tensilelite.SolutionStructs.Solution import Solution

  solution = Solution(_params(gfx1250_iim, -1, **_FUSED), False, True, False, assembler, gfx1250_iim)
  assert solution.get("Valid") and solution["TDMFuse"] == 1, "the TDMFuse 1 solution was rejected or demoted"
  assert tdmSeparateABDescriptors(solution._state) and tdmPairOnEveryWave(solution._state, "A", "B"), \
    "TDMFuse 1 must load A and B through separate descriptor sets on every wave"
  layout = (solution["MacroTile0"], solution["MacroTile1"], solution["MIWaveTile"][1] // solution["VectorWidthB"],
            solution["_TDMStoreLdsPad"], solution["StoreVectorWidth"])
  assert layout == (256, 256, 2, 0, 8)
  src = asm(-1, False, **_FUSED)
  assert _problems(_region(src), **_STAGED) == []
  checks = BRotateChecks(*layout)
  assert checks.swapProblems(src) + checks.stagingProblems(src) == []


def test_split_gsu_dispatch_check_controls(asm):
  """The dispatch check sees the GSU1 TDM arm only through its branch: losing the branch, or retargeting it to a label
  above it, leaves no dispatch and nothing else."""
  region = _region(asm(1, False))
  end = re.search(r"^(label_BRotate_Unswap_End\w*):", region, re.M)
  head, lines = region[:end.end()], region[end.end():].split("\n")
  hits = _dispatches([_code(line) for line in lines])
  assert len(hits) == 1
  for broken in ("s_nop 0", "s_cbranch_scc1 " + end[1]):
    mutated = head + "\n".join(lines[:hits[0]] + [broken] + lines[hits[0] + 1:])
    assert _problems(mutated, **_STAGED) == ["GSU1 TDM store dispatches: 0, expected 1"]


def test_mutation_control_of_the_split_gsu_checks(gp_gfx1250, gfx1250_iim, assembler, monkeypatch):
  """A staging decision that ignores the store's passes, as the kernel's predicate alone made it, must fail: the static
  GSU 1 kernel then skips the swap for GSU == 1 although it stores with buffer_store, and the dynamic one fails the
  check that only the GSU1 pass stores through the TDM block."""
  from tensilelite.Components.TDMStoreInst import tdmStoreAbsorbsBRotate
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly
  monkeypatch.setattr(KernelWriterAssembly, "bRotateTdmStaged",
                      lambda self, kernel, noGSUBranch: tdmStoreAbsorbsBRotate(kernel))
  problems = _problems(_region(_emit(gfx1250_iim, assembler, 1, True)), **_SWAPPED)
  assert problems == ["swap skipped for GSU == 1: True, expected False"]
  with pytest.raises(AssertionError, match=r"\AB-rotate staging needs the TDM block on the GSU1 pass only, not on GSU1\Z"):
    _emit(gfx1250_iim, assembler, -1, True)


def test_optnll_without_split_gsu_keeps_the_swap_on_its_single_pass(asm, gfx1250_iim, assembler, monkeypatch):
  """The OptNLL copy has no GSU branch: it keeps the parity swaps and stores D once through the TDM block from one
  base, while the ordinary copy of the same kernel stages the segments. A staging decision that ignores the missing
  GSU branch must fail on the OptNLL store."""
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly
  src = asm(-1, False, **_NARROW)
  swaps = 4 * _NARROW["mi"][5] * 8
  assert _problems(_region(src, optNll=True), swaps=swaps, **_OPTNLL) == []
  assert _problems(_region(src), swaps=swaps, **_STAGED) == []
  decide = KernelWriterAssembly.bRotateTdmStaged
  monkeypatch.setattr(KernelWriterAssembly, "bRotateTdmStaged",
                      lambda self, kernel, noGSUBranch: decide(self, kernel, False))
  with pytest.raises(AssertionError,
                     match=r"\AB-rotate staging needs the TDM block on the GSU1 pass only, not on OptNLL_MB\Z"):
    _emit(gfx1250_iim, assembler, -1, False, **_NARROW)
