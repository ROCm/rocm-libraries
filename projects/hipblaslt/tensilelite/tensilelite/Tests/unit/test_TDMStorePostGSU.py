# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""TDMStoreInst on the PostGSU kernel: TDMStoreInst covers every store of the final D, so with it on
KernelWriterConversion stores D with tensor_store_from_lds on the architectures with TDM and names the kernel with
TDM_STORE_INST_SUFFIX, which ContractionSolution::outputConversionKernelName appends for the same solutions."""

import os
import re
from types import SimpleNamespace

import pytest

from tensilelite.Common.Types import IsaVersion
from tensilelite.KernelHelperNaming import conversionKernelNames, initConversionKernelObjects
from tensilelite.KernelWriterConversion import TDM_STORE_INST_SUFFIX
from tensilelite.SolutionStructs.Problem import ProblemType

pytestmark = pytest.mark.unit

_TENSILE_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
_KERNEL = re.compile(r'__global__ void (\w+)\(')
_TDM_BLOCK = re.compile(r"#if [^\n]*// TDMStoreInst: store D with tensor_store_from_lds\n.*?#else // TDMStoreInst\n",
                        re.S)
# The LDS flush: six lanes OR 0 into one LDS dword, then the wait that returns once the stores before it reached LDS.
_FLUSH = re.compile(r'asm volatile\("s_mov_b32 %0, exec_lo\\n\\ts_mov_b32 exec_lo, 0x3f\\n\\tv_mov_b32 %1, 0\\n\\t"\s*'
                    r'"ds_or_b32 %1, %1\\n\\ts_mov_b32 exec_lo, %0\\n\\ts_wait_dscnt 0x0"\s*'
                    r': "=&s"\(tdmExec\), "=&v"\(tdmZero\) :: "memory"\);')


def _isaInfoMap():
  return {IsaVersion(12, 5, 0): SimpleNamespace(asmCaps={"v_pk_add_f32": True, "HasTDM": True}),
          IsaVersion(9, 4, 2): SimpleNamespace(asmCaps={"v_pk_add_f32": True, "HasTDM": False})}


class _Solution(dict):
  """The keys initConversionKernelObjects and conversionKernelNames read, a mapping with the _state of Solution."""
  @property
  def _state(self):
    return self


def _solution(tdm, data="B", dest="B", compute="s"):
  problemType = ProblemType({"OperationType": "GEMM", "DataType": data, "DestDataType": dest, "ComputeDataType": compute,
                             "HighPrecisionAccumulate": compute == "s" and data != "S", "Batched": True}, False)
  return _Solution({"ProblemType": problemType, "GlobalSplitU": -1, "GlobalSplitUAlgorithm": "MultipleBuffer",
                    "AdaptiveGemmGSUA": 0, "_GlobalAccumulation": "MultipleBuffer", "ActivationFused": True,
                    "TDMStoreInst": tdm})


def _sources(tdm, **types):
  return [writer.getSourceFileString()[1] for writer in initConversionKernelObjects(_solution(tdm, **types), _isaInfoMap())]


@pytest.mark.parametrize("tdm", [False, True])
def test_postgsu_names_carry_the_suffix_only_when_on(tdm):
  writers = initConversionKernelObjects(_solution(tdm), _isaInfoMap())
  assert writers
  for writer in writers:
    assert writer.getKernelName().endswith(TDM_STORE_INST_SUFFIX) == tdm
    kernels = _KERNEL.findall(writer.getSourceFileString()[1])
    assert kernels and all(name.endswith(TDM_STORE_INST_SUFFIX) == tdm for name in kernels), kernels
  names = conversionKernelNames(_solution(tdm))
  assert names and all(name.endswith(TDM_STORE_INST_SUFFIX) == tdm for name in names), names


@pytest.mark.parametrize("types", [{}, dict(data="S", dest="S"), dict(data="D", dest="D", compute="d"),
                                   dict(data="Z", dest="Z", compute="z")])
def test_postgsu_off_source_is_the_on_source_without_the_tdm_block(types):
  """TDMStoreInst on adds the guarded TDM block in front of the buffer_store of D, which stays the store of the other
  architectures, and the suffix; off emits what it emitted before."""
  for off, on in zip(_sources(False, **types), _sources(True, **types)):
    assert "tensor_store_from_lds" not in off
    stripped = _TDM_BLOCK.sub("", on).replace("#endif // TDMStoreInst\n", "").replace(TDM_STORE_INST_SUFFIX, "")
    assert stripped == off


@pytest.mark.parametrize("types, dataSize, units", [({}, 1, 1), (dict(data="S", dest="S"), 2, 1),
                                                    (dict(data="D", dest="D", compute="d"), 3, 1),
                                                    (dict(data="Z", dest="Z", compute="z"), 3, 2)])
def test_postgsu_tdm_block_stages_and_stores_d(types, dataSize, units):
  """One block per kernel, guarded to the architectures with TDM: the wave stages its vectors, runs the LDS flush on a
  gfx125x target, whose wait also covers the staging stores, and waits for them with s_wait_dscnt 0 alone elsewhere,
  stores each column with one tensor_store_from_lds of data_size elements, waits for its transfers and on a gfx125x
  target flushes again."""
  for src in _sources(True, **types):
    kernels = _KERNEL.findall(src)
    blocks = _TDM_BLOCK.findall(src)
    assert len(blocks) == len(kernels) == src.count("#endif // TDMStoreInst\n")
    for block in blocks:
      guard = block.splitlines()[0]
      assert "defined(__gfx1250__)" in guard and "__gfx942__" not in guard, guard
      staged = block.index("tdmStageD + threadIdx.x")
      flushes = [m.start() for m in _FLUSH.finditer(block)]
      store = block.index('asm volatile("tensor_store_from_lds %0, %1" :: "s"(tdmG0), "s"(tdmG1) : "memory");')
      tensorcnt = block.index('asm volatile("s_wait_tensorcnt 0x0"')
      assert len(flushes) == 2 and staged < flushes[0] < store < tensorcnt < flushes[1], (flushes, store, tensorcnt)
      guards = re.findall(r"^#if (.*) // the LDS flush$", block, re.M)
      assert len(guards) == 2 and all("defined(__gfx1250__)" in g and "__gfx942__" not in g for g in guards), guards
      plain = block.index('asm volatile("s_wait_dscnt 0x0"')
      assert block.count('asm volatile("s_wait_dscnt 0x0"') == 1
      assert flushes[0] < block.index("#else\n", flushes[0]) < plain < block.index("#endif\n", plain) < store
      assert "tdmV8 tdmG1 = {%du << 16, tdmDimHi, 1u << 16, tdmDimHi, 1u, tdmDim, 0u, 0u};" % dataSize in block
      # The asm reads both descriptors from SGPRs: every word is a constant or a readfirstlane result.
      g0 = block[block.index("tdmV4 tdmG0 = {"):block.index("};", block.index("tdmV4 tdmG0 = {"))]
      assert g0.count("__builtin_amdgcn_readfirstlane(") == 3, g0
      for word in ("tdmDim", "tdmDimHi"):
        assert "uint32_t %s = (uint32_t)__builtin_amdgcn_readfirstlane(" % word in block
      assert ("uint32_t tdmUnits = tdmLen * %d;" % units if units > 1 else "uint32_t tdmUnits = tdmLen;") in block
    assert src.count("if(batch_mode != 0) {") == sum(1 for name in kernels if "_GG" not in name)


def test_postgsu_lds_flush_only_on_gfx125x():
  """Only ISA 12.5, the gfx125x targets, takes the LDS flush. Built also for another architecture with TDM, the block
  keeps its guard for both and each flush has a guard of its own for the gfx125x targets, whose #else waits with
  s_wait_dscnt 0; built only for another architecture with TDM, the block has no flush."""
  from tensilelite.Common.Architectures import archMacroNames
  other = IsaVersion(9, 5, 0)
  assert archMacroNames(other)
  tdm = lambda: SimpleNamespace(asmCaps={"v_pk_add_f32": True, "HasTDM": True})
  for isaInfoMap, flushed in (({IsaVersion(12, 5, 0): tdm(), other: tdm()}, True), ({other: tdm()}, False)):
    for writer in initConversionKernelObjects(_solution(True), isaInfoMap):
      blocks = _TDM_BLOCK.findall(writer.getSourceFileString()[1])
      assert blocks
      for block in blocks:
        assert all(m in block.splitlines()[0] for m in archMacroNames(other)), block.splitlines()[0]
        guards = re.findall(r"^#if (.*) // the LDS flush$", block, re.M)
        assert block.count('asm volatile("s_wait_dscnt 0x0"') == 1
        if flushed:
          assert len(_FLUSH.findall(block)) == 2 and len(guards) == 2, guards
          assert all("defined(__gfx1250__)" in g and not any(m in g for m in archMacroNames(other)) for g in guards)
        else:
          assert not guards and "ds_or_b32" not in block


def test_size_mapping_carries_tdm_store_inst(gp_gfx1250, gfx1250_iim, assembler):
  """The library hands TDMStoreInst to the runtime as SizeMapping.tdmStoreInst, from which outputConversionKernelName
  appends the suffix."""
  from tensilelite.Contractions import SizeMapping
  from tensilelite.SolutionStructs.Solution import Solution
  from test_TDMStoreInst import _MT128, _params
  for tdm in (False, True):
    over = {"GlobalSplitU": -1, **({"TDMStoreInst": True} if tdm else {})}
    sol = Solution(_params(gfx1250_iim, _MT128, **over), False, True, False, assembler, gfx1250_iim)
    assert sol["Valid"]
    assert SizeMapping.FromOriginalState(sol._state).tdmStoreInst is tdm


def test_the_runtime_appends_the_same_suffix():
  """The runtime builds the name of the PostGSU kernel it launches, so it appends the suffix for the same solutions."""
  path = os.path.join(_TENSILE_ROOT, "..", "src", "ContractionSolution.cpp")
  if not os.path.exists(path):
    pytest.skip("the runtime sources are not beside the package")
  with open(path) as handle:
    src = handle.read()
  body = src[src.index("ContractionSolution::outputConversionKernelName("):]
  body = body[:body.index("return name;")]
  assert re.search(r'if\(sizeMapping\.tdmStoreInst\)\s*\{\s*name \+= "%s";' % TDM_STORE_INST_SUFFIX, body)
