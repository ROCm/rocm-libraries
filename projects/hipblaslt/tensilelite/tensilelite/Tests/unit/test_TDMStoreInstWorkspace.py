# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for the workspace writes TDMStoreInst stores through the TDM block: the solutions whose workspace writes
take the block (_TDMStoreWorkspace) and every bypass that keeps them on buffer_store without rejecting the solution,
the store blocks they pick, the LDS they reserve, the pad and pitch of the staged workspace tile, the LDS and register
limits under which they keep buffer_store, and the workspace stores they emit."""

import importlib
import re
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
from rocisa.enum import CacheScope, RegisterType
from rocisa.register import RegisterPool

from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Common.ValidParameters import checkParametersAreValid, validParameters
from tensilelite.Components.TDMStoreInst import DS_OFFSET_MAX, TDM_STORE_FLUSH_SGPRS, TDM_TILE_DIM_MAX, \
  storesWorkspace, tdmStoreBlocks, tdmStoreCoherentModifiers, tdmStoreLdsPads, tdmStoreLdsReservation, tdmStorePitch, \
  tdmStoreRejectReason, tdmStoreSinglePath, tdmStoreVectorRejectReason, tdmStoreWorkspaceBatchFits, \
  tdmStoreWorkspaceBypassReason, tdmStoreWorkspaceFits, tdmStoreWorkspaceLdsBytes, tdmStoreWorkspaceLdsPads, \
  tdmStoreWorkspaceVectorBypassReason
from tensilelite.SolutionStructs.Naming import getKernelNameMin

from test_TDMStoreInst import _CLOSE, _FLUSH_BARRIER, _INT32, _LABEL, _MT128, _PARTIAL_STORE, _SIDE_EFFECTS, \
  _SLOT_STORE, _STREAMK, _TD_STORE, _ZGEMM, _code, _descriptorTile0, _emit_asm, _fp64_params, _kernel, _state, _stores, \
  emit_asm

pytestmark = pytest.mark.unit
# The module, not the Solution class of the same name the package exports.
SolutionModule = importlib.import_module("tensilelite.SolutionStructs.Solution")
TDMStoreInstModule = importlib.import_module("tensilelite.Components.TDMStoreInst")


def _inst(**overrides):
  """A TDMStoreInst solution of a GlobalSplitU=-1 MultipleBuffer kernel, with `overrides` applied."""
  return _state(**dict({"GlobalSplitU": -1}, **overrides))


def test_one_switch():
  """TDMStoreInst is the only switch: the workspace writes have no parameter of their own, and _TDMStoreWorkspace is
  derived by Solution, never set."""
  assert "TDMStoreWorkspace" not in validParameters
  assert "_TDMStoreWorkspace" not in validParameters


def test_nothing_without_tdm_store_inst():
  assert tdmStoreWorkspaceBypassReason(_inst(TDMStoreInst=False)) == "TDMStoreInst is off"
  assert tdmStoreWorkspaceVectorBypassReason(_inst(TDMStoreInst=False, StoreVectorWidth=6)) is None


@pytest.mark.parametrize("dest, hpa", [("b", True), ("h", True), ("s", False)])
def test_takes_the_gsu_multiple_buffer_workspace(dest, hpa):
  """The GSU>1 pass of a GlobalSplitU=-1 MultipleBuffer kernel, for a D of any type the fp32 compute type writes."""
  state = _inst(DestDataType=DataType(dest), HighPrecisionAccumulate=hpa)
  assert tdmStoreRejectReason(state) is None
  assert tdmStoreWorkspaceBypassReason(state) is None


@pytest.mark.parametrize("assignment", ["StaticGrid", "DynamicWorkQueue", "Hybrid"])
@pytest.mark.parametrize("rap", [0, 1])
def test_takes_the_streamk_parallel_reduction_copy(assignment, rap):
  """A non-atomic StreamK kernel writes its parallel-reduction copy as a MultipleBuffer slice, with every work
  assignment and with ReuseAcrossPersistent."""
  state = _inst(**dict(_STREAMK, WorkAssignment=assignment, ReuseAcrossPersistent=rap))
  assert tdmStoreRejectReason(state) is None
  assert tdmStoreWorkspaceBypassReason(state) is None


_STREAMK_COPY = "the parallel-reduction copy of a StreamK kernel is a MultipleBuffer slice only with " \
  "GlobalSplitUAlgorithm MultipleBuffer and without AdaptiveGemmGSUA"
_ATOMIC = "GlobalSplitUAlgorithm %s adds the GSU slices atomically, and the TDM has no atomic store"
_MBSK = "the MultipleBufferSingleKernel slots keep buffer_store, whose read-back by the reducing workgroup hits in L2"


@pytest.mark.parametrize("overrides, reason", [
  ({"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0}, "a DataParallel kernel writes no workspace"),
  (dict(_STREAMK, GlobalSplitUAlgorithm="MultipleBufferSingleKernel"), _STREAMK_COPY),
  (dict(_STREAMK, AdaptiveGemmGSUA=1), _STREAMK_COPY),
  (dict(_STREAMK, CompactLoopStore=True),
   "a StreamK kernel with CompactLoopStore stores its partial tiles in a runtime loop"),
  ({"GlobalSplitUAlgorithm": "SingleBuffer"}, _ATOMIC % "SingleBuffer"),
  ({"GlobalSplitUAlgorithm": "AtomicDest"}, _ATOMIC % "AtomicDest"),
  ({"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel"}, _MBSK),
  ({"GlobalSplitU": 2, "GlobalSplitUAlgorithm": "MultipleBufferSingleKernel"}, _MBSK),
])
def test_bypasses_what_it_does_not_cover(overrides, reason):
  """Every workspace write the block does not take keeps buffer_store with the reason, while TDMStoreInst still takes
  the solution: a workspace write never rejects one."""
  state = _inst(**overrides)
  assert tdmStoreRejectReason(state) is None
  assert tdmStoreWorkspaceBypassReason(state) == reason


@pytest.mark.parametrize("effect", ["UseE", "Gradient", "UseGateResidual", "OutputAmaxD"])
def test_outputs_beyond_c_and_d_leave_the_workspace_to_the_block(effect):
  """The GSU>1 pass writes none of the per-element outputs beyond C and D, so they do not keep its workspace on
  buffer_store."""
  assert tdmStoreWorkspaceBypassReason(_inst(**{effect: True})) is None


@pytest.mark.parametrize("ct", ["i", "d", "c", "z"])
def test_every_admitted_compute_type_leaves_the_workspace_to_the_block(ct):
  """The block moves the bits of the partials and takes their element size, so int32, fp64, complex float and complex
  double workspaces go through it like an fp32 one."""
  assert tdmStoreWorkspaceBypassReason(_inst(DestDataType=DataType(ct), ComputeDataType=DataType(ct))) is None


@pytest.mark.parametrize("algorithm", ["MultipleBuffer", "MultipleBufferSingleKernel"])
def test_adaptive_gemm_gsua_leaves_its_mb_workspace_to_the_block(algorithm):
  """AdaptiveGemmGSUA holds the MultipleBuffer and the MultipleBufferSingleKernel store of its GSU>1 pass, compiled with
  either algorithm: the block takes the first, and the accumulation of each store, not a bypass of the kernel, keeps
  the second on buffer_store. A MultipleBufferSingleKernel kernel without it holds the slots alone and keeps them on
  buffer_store."""
  assert tdmStoreWorkspaceBypassReason(_inst(AdaptiveGemmGSUA=1, GlobalSplitUAlgorithm=algorithm)) is None
  assert tdmStoreWorkspaceBypassReason(_inst(GlobalSplitUAlgorithm="MultipleBufferSingleKernel")) == _MBSK


@pytest.mark.parametrize("algorithm", ["MultipleBuffer", "MultipleBufferSingleKernel"])
def test_adaptive_gemm_gsua_stores_its_mb_workspace_through_tdm(gp_gfx1250, gfx1250_iim, assembler, capsys, algorithm):
  """AdaptiveGemmGSUA picks MultipleBuffer or MultipleBufferSingleKernel for its GSU>1 pass at run time and holds the
  store of each, compiled with either algorithm. The block takes the MultipleBuffer slice: MB is one TDM block in place
  of its cascade, while the MultipleBufferSingleKernel slots of MBSK keep buffer_store, whose read-back hits in L2."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm=algorithm,
                       AdaptiveGemmGSUA=1)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  stores = _stores(asm)
  mb = stores[("MB", "0")]
  assert len(mb["then"]) == 1 and mb["tdm"] == mb["then"], mb
  assert not mb["nonEdge"] and not mb["buffer"], mb
  assert ("MBSK", "0") in stores and stores[("MBSK", "0")]["stores"] and _TD_STORE.search(asm), sorted(stores)


@pytest.mark.parametrize("case", ["lds", "registers"])
def test_an_mbsk_compiled_gsua_kernel_keeps_its_mb_store_on_buffer_store_where_it_does_not_fit(
    gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, case):
  """An AdaptiveGemmGSUA kernel compiled with MultipleBufferSingleKernel weighs the workspace tile of its MB store
  against its own LDS and registers. Where the tile does not fit even unpadded, or the registers of the TDM block do not
  fit at the MB store, the MB store keeps buffer_store like the slots of MBSK, and the kernel stays valid."""
  args = dict(TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm="MultipleBufferSingleKernel", AdaptiveGemmGSUA=1)
  if case == "registers":
    _noWorkspaceRegisters(monkeypatch)
  else:
    base, _ = _emit_asm(gfx1250_iim, assembler, **args)
    assert base.get("Valid") and base.get("_TDMStoreWorkspace"), capsys.readouterr().out
    args["MaxLDS"] = base["_TDMStoreLdsOffset"] + base["MacroTile0"] * base["MacroTile1"] * 4 - 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, **args)
  assert sol.get("Valid") and asm, capsys.readouterr().out
  assert bool(sol.get("_TDMStoreWorkspace")) == (case == "registers")
  stores = _stores(asm)
  assert stores[("MB", "0")]["stores"] and not stores[("MB", "0")]["tdm"], stores[("MB", "0")]
  assert stores[("MBSK", "0")]["stores"] and _TD_STORE.search(asm), sorted(stores)


def test_a_complex_double_workspace_goes_through_one_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """A complex double GEMM with GlobalSplitU=-1 MultipleBuffer writes 16-byte partials in its GSU>1 pass, two 8-byte
  data_size units each, as for D: its workspace store, MB, is one TDM block in place of its cascade."""
  sol, asm = emit_asm(gfx1250_iim, assembler, _fp64_params(TDMStoreInst=True, StoreVectorWidth=1, GlobalSplitU=-1,
                                                           GlobalSplitUAlgorithm="MultipleBuffer", ProblemType=_ZGEMM))
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  workspace = _stores(asm)[("MB", "0")]
  assert len(workspace["then"]) == 1 and workspace["tdm"] == workspace["then"], workspace
  assert not workspace["nonEdge"] and not workspace["buffer"], workspace


def _partialsFlushes(asm):
  """The flushes of the StreamK partial tiles in asm, each from the data_size of its own descriptor to the wait for its
  store, as text. The flush sets data_size and then reads the first thread id, the waveId and the LDS address of the
  wave's part; only a scheduling wait or a VGPR bank select (s_delay_alu, s_nop, s_set_vgpr_msb) comes between those,
  so the data_size line taken is that flush's own and never another descriptor's."""
  lines = asm.splitlines()
  ends = [i for i, line in enumerate(lines) if "wait for the TDM store of the partial tile" in line]
  flushes = []
  for part in (i for i, line in enumerate(lines) if "LDS address of the wave's part" in line):
    start = max(i for i in range(part) if "first thread id" in lines[i]) - 1
    while _code(lines[start]).startswith(("s_delay_alu", "s_nop", "s_set_vgpr_msb")):
      start -= 1
    assert "Set data_size to" in lines[start] and part - start <= 8, lines[start:part + 1]
    flushes.append("\n".join(lines[start:min(end for end in ends if end > part) + 1]))
  return flushes


def _immediate(text, comment):
  """The immediate of the instruction in text whose comment is comment."""
  return int(re.search(r",\s*(0x[0-9a-fA-F]+|\d+)\s*//\s*" + re.escape(comment), text).group(1), 0)


# The kernels of test_a_streamk_partial_tile_counts_tdm_data_size_units, as (StreamK, bytes of a partial element). Complex
# double and fp64 have only VALU kernels here, and their StreamK 4 and 5 kernels exceed the SGPR budget with TDMStoreInst
# on or off, so StreamK 4 and 5 run with the 4-byte partials of the default kernel, which take the same flush.
_PARTIAL_TILE_CASES = [(3, 16), (3, 8), (3, 4), (4, 4), (5, 4)]


@pytest.mark.parametrize("streamk, bpe", _PARTIAL_TILE_CASES, ids=["sk%u_%ub" % case for case in _PARTIAL_TILE_CASES])
def test_a_streamk_partial_tile_counts_tdm_data_size_units(gp_gfx1250, gfx1250_iim, assembler, capsys, streamk, bpe):
  """A StreamK partial tile of 16-byte elements goes through the TDM block as two 8-byte data_size units per element,
  in which tensor_dim0, tile_dim0 and the row stride count, as in the D and workspace descriptors: tile_dim0 is
  2 * WavefrontSize * gwvw, from the bytes of a wave's row, and the row stride, a row of every wave, is doubled. An
  element of at most 8 bytes is one unit. StreamK 3, 4 and 5 write their partial tiles through this one flush."""
  units = bpe // min(bpe, 8)
  if bpe == 4:
    sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, StreamK=streamk)
  else:
    overrides = dict(TDMStoreInst=True, StoreVectorWidth=1, StreamK=streamk, GlobalSplitU=0)
    if bpe == 16:
      overrides["ProblemType"] = _ZGEMM
    sol, asm = emit_asm(gfx1250_iim, assembler, _fp64_params(**overrides))
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace") and asm, capsys.readouterr().out
  assert int(sol["ProblemType"]["ComputeDataType"].numBytes()) == bpe
  assert not _PARTIAL_STORE.search(asm), "a partial tile kept buffer_store"
  flushes = _partialsFlushes(asm)
  assert flushes
  for flush in flushes:
    rowElements = _immediate(flush, "byte offset of the wave's columns") // bpe
    assert "Set data_size to %u" % ((bpe // units).bit_length() - 1) in flush, flush
    assert _immediate(flush, "tensor_dim0 = the elements of the wave's columns") == rowElements * units, flush
    assert re.search(r"set tile0 to %u\b" % (rowElements * units), flush), flush
    assert _immediate(flush, "row stride: a row of every wave") == TDMStoreInstModule._partialsWaves(sol) * rowElements
    assert ("stride in data_size units" in flush) == (units == 2), flush


@pytest.mark.parametrize("gsu", [1, 2, -1])
def test_the_static_gsu_does_not_decide_the_workspace(gsu):
  """GlobalSplitU is not in the kernel name, so the workspace decision cannot depend on it: a MultipleBuffer kernel takes
  the workspace at a static GlobalSplitU of 1 as at 2 or -1."""
  assert tdmStoreWorkspaceBypassReason(_inst(GlobalSplitU=gsu)) is None


# The random token some labels carry, which differs between two emissions of one kernel.
_RANDOM_LABEL = re.compile(r"(label_\w*?)_[0-9A-Za-z]{16}(?=(_\d+)?(:|\s|$))")


@pytest.mark.parametrize("config", ["bf16", "complex_double"])
def test_kernels_of_one_name_emit_one_code_at_every_static_gsu(gp_gfx1250, gfx1250_iim, assembler, capsys, config):
  """A GlobalSplitU=1 kernel and the GlobalSplitU=-1 kernel of the same configuration share a kernel name, since
  GlobalSplitU is not in it, and both hold the GSU>1 pass. They emit the same assembly apart from the random tokens of
  some labels, with the workspace store of that pass as one TDM block."""
  def kernel(gsu):
    if config == "bf16":
      return _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=gsu, GlobalSplitUAlgorithm="MultipleBuffer")
    return emit_asm(gfx1250_iim, assembler, _fp64_params(TDMStoreInst=True, StoreVectorWidth=1, GlobalSplitU=gsu,
                                                         GlobalSplitUAlgorithm="MultipleBuffer", ProblemType=_ZGEMM))
  (one, oneAsm), (dyn, dynAsm) = kernel(1), kernel(-1)
  assert one.get("Valid") and dyn.get("Valid"), capsys.readouterr().out
  assert one.get("_TDMStoreWorkspace") and dyn.get("_TDMStoreWorkspace")
  assert _RANDOM_LABEL.sub(r"\1_RND", oneAsm) == _RANDOM_LABEL.sub(r"\1_RND", dynAsm)
  workspace = _stores(oneAsm)[("MB", "0")]
  assert len(workspace["then"]) == 1 and workspace["tdm"] == workspace["then"], workspace


@pytest.mark.parametrize("svw", [1, 2, 4, 8, 16])
def test_stages_whole_fp32_vectors(svw):
  """fp32 vectors of 4, 8, 16, 32 and 64 bytes, staged as 4-, 8- or 16-byte DS stores or 32-byte pieces."""
  assert tdmStoreWorkspaceVectorBypassReason(_inst(StoreVectorWidth=svw, _TDMStoreWorkspace=True)) is None


@pytest.mark.parametrize("dest, compute", [("f8", "s"), ("b", "s"), ("h", "s"), ("s", "s"), ("i", "i"), ("d", "d"),
                                           ("c", "c"), ("z", "z")])
def test_an_unstageable_workspace_vector_has_an_unstageable_d_vector(dest, compute):
  """For every admitted pair of D and compute element sizes, (1, 4), (2, 4), (4, 4), (8, 8) and (16, 16), every store
  vector width whose workspace vector the staging cannot write also gives a D vector it cannot write, so
  tdmStoreVectorRejectReason turns the solution away first and no admitted type reaches the workspace check."""
  for svw in range(1, 65):
    state = _inst(DestDataType=DataType(dest), ComputeDataType=DataType(compute), StoreVectorWidth=svw,
                  _TDMStoreWorkspace=True)
    if tdmStoreWorkspaceVectorBypassReason(state):
      assert tdmStoreVectorRejectReason(state), (dest, compute, svw)


@pytest.mark.parametrize("svw", [5, 6, 12])
def test_fp32_vectors_the_staging_does_not_cover_keep_buffer_store(svw):
  """20 and 24 bytes have no DS store, and 48 bytes are not a multiple of 32."""
  assert tdmStoreWorkspaceVectorBypassReason(_inst(StoreVectorWidth=svw, _TDMStoreWorkspace=True)) == \
    "the TDM block stages workspace vectors of 1, 2, 4, 8, 16 or a multiple of 32 bytes, not %u (vector width %u)" \
    % (4 * svw, svw)


def _blocks(inst=True, flag=True, accumulation="MultipleBuffer", atomic=False, edge=True, vectorWidths=(8, 1)):
  return tdmStoreBlocks({"TDMStoreInst": inst, "_TDMStoreWorkspace": flag, "_GlobalAccumulation": accumulation,
                         "MbskPrefetchMethod": 0}, edge, atomic, list(vectorWidths))


def test_picks_every_block_of_the_workspace_store():
  """A _TDMStoreWorkspace kernel sends the whole store-width cascade of its workspace store through the TDM block, and
  only that store: the atomic, partial-tile and MultipleBufferSingleKernel stores get no block, and the final-D stores
  take theirs with or without the flag."""
  cascade = [8, 4, 2, 1]
  assert _blocks(vectorWidths=cascade) == set(cascade)
  assert _blocks(edge=False, vectorWidths=cascade[:1]) == {8}
  assert _blocks(flag=False) == set()
  assert _blocks(inst=False) == set()
  for accumulation in ("PartialsBuffer", "MultipleBufferSingleKernel", "SingleBuffer"):
    assert _blocks(accumulation=accumulation, atomic=True) == set(), accumulation
  assert _blocks(atomic=True) == set()
  for flag in (False, True):
    assert _blocks(flag=flag, accumulation=None, vectorWidths=cascade) == set(cascade), flag


@pytest.mark.parametrize("accumulation", [None, "PartialsBuffer", "MultipleBuffer", "MultipleBufferSingleKernel",
                                          "SingleBuffer"])
@pytest.mark.parametrize("atomic", [False, True])
def test_stores_workspace_predicate(accumulation, atomic):
  assert storesWorkspace({"_GlobalAccumulation": accumulation}, atomic) == \
    (not atomic and accumulation == "MultipleBuffer")


@pytest.mark.parametrize("effect", [None, "UseE", "Gradient", "UseGateResidual", "OutputAmaxD"])
def test_single_path_covers_the_workspace_store(effect):
  """tensor_dim bounds the GSU slice like D, so the workspace store with edge blocks goes to generateBetaModules as
  one TDM block, also in a kernel with per-element outputs beyond C and D, whose GSU>1 pass writes none of them; the
  final-D store of such a kernel keeps its cascade. Without _TDMStoreWorkspace, and for any other accumulation, the
  workspace store keeps its cascade."""
  pt = {"UseE": False, "Gradient": False, "UseGateResidual": False, "OutputAmaxD": False}
  if effect:
    pt[effect] = True
  kernel = lambda flag, accumulation="MultipleBuffer": {
    "TDMStoreInst": True, "_TDMStoreWorkspace": flag, "_GlobalAccumulation": accumulation,
    "MbskPrefetchMethod": 0, "ProblemType": pt}
  assert tdmStoreSinglePath(kernel(True), True, False)
  assert tdmStoreSinglePath(kernel(False, None), True, False) == (effect is None)
  assert not tdmStoreSinglePath(kernel(True), False, False)
  assert not tdmStoreSinglePath(kernel(True), True, True)
  assert not tdmStoreSinglePath(kernel(False), True, False)
  for accumulation in ("SingleBuffer", "MultipleBufferSingleKernel"):
    assert not tdmStoreSinglePath(kernel(True, accumulation), True, True), accumulation


@pytest.mark.parametrize("inst, flag, dest, bpe", [
  (False, False, "b", 0), (True, False, "b", 2), (True, True, "b", 4), (True, True, "s", 4),
])
def test_lds_bytes_hold_the_wider_staged_tile(inst, flag, dest, bpe):
  """The GSU == 1 and GSU>1 branches never run together, so one reservation of the wider elements serves both."""
  state = {"TDMStoreInst": inst, "_TDMStoreWorkspace": flag, "MacroTile0": 256, "MacroTile1": 128,
           "NumThreads": 128, "WavefrontSize": 32,
           "ProblemType": {"DestDataType": DataType(dest), "ComputeDataType": DataType("s")}}
  assert tdmStoreLdsReservation(state) == 256 * 128 * bpe


def test_dynamic_gsu_stores_the_workspace_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """GlobalSplitU=-1 MultipleBuffer with TDMStoreInst: the workspace store of the GSU>1 branch, MB, is one TDM block of
  the store vector width in place of its cascade, with no buffer_store to SrdD left in it, and the final-D store of
  the GSU == 1 branch goes through the block as well."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=-1,
                       GlobalSplitUAlgorithm="MultipleBuffer")
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  stores = _stores(asm)
  workspace = stores[("MB", "0")]
  assert len(workspace["then"]) == 1 and workspace["tdm"] == workspace["then"], workspace
  assert not workspace["nonEdge"] and not workspace["buffer"], workspace
  for beta in "01":
    assert stores[("GSU1", beta)]["tdm"], beta


def test_static_gsu_multiple_buffer_stores_its_slices_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler,
                                                                             capsys):
  """A static GlobalSplitU=2 MultipleBuffer kernel shares its code with GlobalSplitU=-1. TDMStoreInst takes it for the
  workspace slices of the GSU>1 pass it runs: their store, MB, is one TDM block in place of its cascade, and the
  final-D store of its GSU == 1 path, which a split-K setting can select, goes through the block as well."""
  assert tdmStoreRejectReason(_inst(GlobalSplitU=2)) is None
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=2,
                       GlobalSplitUAlgorithm="MultipleBuffer")
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  stores = _stores(asm)
  workspace = stores[("MB", "0")]
  assert len(workspace["then"]) == 1 and workspace["tdm"] == workspace["then"], workspace
  assert not workspace["nonEdge"] and not workspace["buffer"], workspace
  for beta in "01":
    assert stores[("GSU1", beta)]["tdm"], beta


@pytest.mark.parametrize("case", ["bypass", "lds", "vector", "registers"])
def test_a_static_gsu_multiple_buffer_without_its_workspace_on_tdm_stores_d_through_it(gp_gfx1250, gfx1250_iim,
                                                                                      assembler, capsys, monkeypatch,
                                                                                      case):
  """TDMStoreInst takes a static GlobalSplitU=2 MultipleBuffer kernel whether or not its workspace slices go through
  the TDM block. Where they keep buffer_store, after a workspace bypass, the LDS degradation, the vector check (forced
  here: no admitted type reaches it) or the register check of the kernel writer, the kernel stays valid: its MB store
  keeps buffer_store, and the final-D store of its GSU == 1 path still goes through the block."""
  args = dict(TDMStoreInst=True, GlobalSplitU=2, GlobalSplitUAlgorithm="MultipleBuffer")
  if case == "bypass":
    _noWorkspace(monkeypatch)
  elif case == "vector":
    monkeypatch.setattr(SolutionModule, "tdmStoreWorkspaceVectorBypassReason", lambda state: "kept on buffer_store")
  elif case == "registers":
    _noWorkspaceRegisters(monkeypatch)
  else:
    base, _ = _emit_asm(gfx1250_iim, assembler, **args)
    assert base.get("Valid") and base.get("_TDMStoreWorkspace"), capsys.readouterr().out
    args["MaxLDS"] = base["_TDMStoreLdsOffset"] + base["MacroTile0"] * base["MacroTile1"] * 4 - 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, **args)
  assert sol.get("Valid") and asm, capsys.readouterr().out
  assert bool(sol.get("_TDMStoreWorkspace")) == (case == "registers")
  stores = _stores(asm)
  assert stores[("MB", "0")]["stores"] and not stores[("MB", "0")]["tdm"], stores[("MB", "0")]
  for beta in "01":
    assert stores[("GSU1", beta)]["tdm"], beta


# Workspaces the block does not take, one per kind of reason: each keeps buffer_store as in a kernel without one.
_KEPT_ON_BUFFER_STORE = {
  "single_buffer": {"GlobalSplitU": -1, "GlobalSplitUAlgorithm": "SingleBuffer"},
  "mbsk": {"GlobalSplitU": -1, "GlobalSplitUAlgorithm": "MultipleBufferSingleKernel", "MbskPrefetchMethod": 0},
  "streamk_compact_loop_store": {"StreamK": 3, "CompactLoopStore": True, "mi": _MT128},
}


@pytest.mark.parametrize("overrides", list(_KEPT_ON_BUFFER_STORE.values()), ids=list(_KEPT_ON_BUFFER_STORE))
def test_a_bypassed_workspace_keeps_the_solution(gp_gfx1250, gfx1250_iim, assembler, capsys, overrides):
  """A kernel whose workspace writes the block does not take stays valid with TDMStoreInst, without _TDMStoreWorkspace:
  D goes through the block and the workspace keeps buffer_store, exactly as in a kernel without a workspace."""
  args = dict(overrides)
  mi = args.pop("mi", None)
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=mi, TDMStoreInst=True, **args)
  assert sol.get("Valid"), capsys.readouterr().out
  assert "_TDMStoreWorkspace" not in sol
  assert "tensor_store_from_lds" in asm
  assert re.search(r"^\s*buffer_(store|atomic)\S* ", asm, re.M)


def test_the_gate_residual_stores_the_workspace_through_one_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """A GlobalSplitU=-1 MultipleBuffer kernel with the gate residual writes it only in its GSU == 1 path, so its
  workspace store, MB, is one TDM block in place of its cascade like that of any other kernel, while the final-D store
  of the GSU == 1 path keeps the edge blocks the gate residual needs. The paths of such a kernel carry the gate
  variant before their name (G0_MB, G1_GSU1, ...)."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=-1,
                       GlobalSplitUAlgorithm="MultipleBuffer", ProblemType=_SIDE_EFFECTS["gate_residual"])
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  stores = _stores(asm)
  workspace = [stores[k] for k in sorted(stores) if k[0].split("_")[-1] == "MB" and "OptNLL" not in k[0]]
  assert workspace, sorted(stores)
  for block in workspace:
    assert len(block["then"]) == 1 and block["tdm"] == block["then"], block
    assert not block["nonEdge"] and not block["buffer"], block
  final = [stores[k] for k in sorted(stores) if k[0].split("_")[-1] == "GSU1"]
  assert final and all(block["tdm"] and block["nonEdge"] for block in final), sorted(stores)


def test_an_int32_workspace_goes_through_one_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """An int8 GEMM with GlobalSplitU=-1 MultipleBuffer writes int32 partials in its GSU>1 pass. The block moves their
  bits as it moves fp32 partials, so the workspace store, MB, is one TDM block in place of its cascade."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 64, 1, 1, 2, 2, 2, 2], TDMStoreInst=True, GlobalSplitU=-1,
                       GlobalSplitUAlgorithm="MultipleBuffer", StoreVectorWidth=1, ProblemType=_INT32)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  workspace = _stores(asm)[("MB", "0")]
  assert len(workspace["then"]) == 1 and workspace["tdm"] == workspace["then"], workspace
  assert not workspace["nonEdge"] and not workspace["buffer"], workspace


def test_a_workspace_tile_that_does_not_fit_keeps_buffer_store(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                               monkeypatch):
  """With MaxLDS one byte below what the staged fp32 workspace tile takes even without a pad, the kernel degrades the
  workspace first: its writes keep buffer_store, D still goes through the block, and the kernel is the one TDMStoreInst
  builds without a workspace at the same MaxLDS."""
  args = dict(TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm="MultipleBuffer")
  base, _ = _emit_asm(gfx1250_iim, assembler, **args)
  assert base.get("Valid") and base.get("_TDMStoreWorkspace"), capsys.readouterr().out
  args["MaxLDS"] = base["_TDMStoreLdsOffset"] + base["MacroTile0"] * base["MacroTile1"] * 4 - 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, **args)
  assert sol.get("Valid") and "_TDMStoreWorkspace" not in sol, capsys.readouterr().out
  assert "_TDMStoreWorkspaceLdsPad" not in sol
  stores = _stores(asm)
  assert stores[("MB", "0")]["stores"] and not stores[("MB", "0")]["tdm"], stores[("MB", "0")]
  for beta in "01":
    assert stores[("GSU1", beta)]["tdm"], beta
  _noWorkspace(monkeypatch)
  ref, refAsm = _emit_asm(gfx1250_iim, assembler, **args)
  assert ref.get("Valid"), capsys.readouterr().out
  for key in ("LdsNumBytes", "_TDMStoreLdsOffset", "_TDMStoreLdsPad"):
    assert sol[key] == ref[key], key
  assert _normalised(asm) == _normalised(refAsm)


@pytest.mark.parametrize("algorithm, gsua", [("MultipleBuffer", 0), ("MultipleBufferSingleKernel", 1)],
                         ids=["mb", "gsua_mbsk"])
@pytest.mark.parametrize("mi, depthU, kept", [(None, 64, True), (_MT128, 32, False)], ids=["mt256_du64", "mt128_du32"])
def test_a_workspace_tile_that_lowers_lds_occupancy_keeps_buffer_store(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                      monkeypatch, mi, depthU, kept, algorithm, gsua):
  """The staged fp32 workspace tile shares the region of the D tile. Where it takes the kernel's LDS past what lets a CU
  hold as many workgroups as the kernel that stages D alone, as at MT128x128 with DepthU 32, the workspace writes keep
  buffer_store and the kernel is the one TDMStoreInst builds without a workspace; where the workgroups stay, as at
  MT256x256 with DepthU 64, the workspace stays on the block. The MB store of an AdaptiveGemmGSUA kernel compiled with
  MultipleBufferSingleKernel is weighed against that kernel's LDS the same way."""
  args = dict(TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm=algorithm, AdaptiveGemmGSUA=gsua, DepthU=depthU)
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=mi, **args)
  assert sol.get("Valid"), capsys.readouterr().out
  assert ("_TDMStoreWorkspace" in sol) == kept
  if not kept:
    _noWorkspace(monkeypatch)
    ref, refAsm = _emit_asm(gfx1250_iim, assembler, mi=mi, **args)
    assert ref.get("Valid"), capsys.readouterr().out
    assert sol["LdsNumBytes"] == ref["LdsNumBytes"]
    assert _normalised(asm) == _normalised(refAsm)


def test_a_d_tile_that_does_not_fit_is_rejected(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """With MaxLDS one byte below what the staged D tile takes without a pad, dropping the workspace is not enough, and
  the kernel is rejected as the TDMStoreInst kernel without a workspace is, with the D tile named."""
  args = dict(TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm="MultipleBuffer")
  base, _ = _emit_asm(gfx1250_iim, assembler, **args)
  assert base.get("Valid") and base.get("_TDMStoreWorkspace"), capsys.readouterr().out
  unpadded = base["MacroTile0"] * base["MacroTile1"] * int(base["ProblemType"]["DestDataType"].numBytes())
  small, asm = _emit_asm(gfx1250_iim, assembler, MaxLDS=base["_TDMStoreLdsOffset"] + unpadded - 1, **args)
  assert not small.get("Valid") and asm is None
  assert "TDMStoreInst stages a %u-byte D tile" % unpadded in capsys.readouterr().out


def test_lds_reject_names_no_staged_tile_that_fits(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """At MT128x128 with DepthU 256 the main-loop buffers take more LDS than the staged fp32 workspace tile. With MaxLDS
  one byte below the kernel's LDS, the reject comes from those buffers, so it names no staged tile."""
  args = dict(mi=_MT128, DepthU=256, TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm="MultipleBuffer")
  base, _ = _emit_asm(gfx1250_iim, assembler, **args)
  assert base.get("Valid") and base.get("_TDMStoreWorkspace"), capsys.readouterr().out
  assert base["_TDMStoreLdsOffset"] + tdmStoreLdsReservation(base) < base["LdsNumBytes"]
  sol, asm = _emit_asm(gfx1250_iim, assembler, MaxLDS=base["LdsNumBytes"] - 1, **args)
  out = capsys.readouterr().out
  assert not sol.get("Valid") and asm is None, out
  assert re.search(r"Kernel Uses \d+ > \d+ bytes of LDS", out) and "TDMStoreInst stages" not in out, out


def _noWorkspace(monkeypatch):
  """Keep every workspace write on buffer_store, as a bypass reason does."""
  monkeypatch.setattr(SolutionModule, "tdmStoreWorkspaceBypassReason", lambda state: "kept on buffer_store")


def _noWorkspaceRegisters(monkeypatch):
  """Fail the register check of the kernel writer (tdmStoreWorkspaceFits) for every workspace store, as a kernel without
  the registers of the TDM block left at that store would."""
  monkeypatch.setattr(TDMStoreInstModule, "tdmStoreWorkspaceFits", lambda writer, batchSgprs, vgprs: False)


def _registerCheck(maxSgpr, maxVgpr=8, sgprHole=5):
  """A writer for tdmStoreWorkspaceFits whose pool of 16 SGPRs has them all checked out but sgprHole, and whose VGPR
  pool is empty."""
  sgprs = RegisterPool(0, RegisterType.Sgpr, False)
  for _ in range(16):
    sgprs.checkOut(1, "held")
  sgprs.checkIn(sgprHole)
  return SimpleNamespace(sgprPool=sgprs, vgprPool=RegisterPool(0, RegisterType.Vgpr, False),
                         states=SimpleNamespace(regCaps={"MaxSgpr": maxSgpr, "MaxVgpr": maxVgpr}))


def test_the_register_check_places_each_temporary_as_the_writer_would():
  """The batch's SGPRs and then each temporary of the flush go to the first free run of their alignment, where the
  allocations held together would put them. The odd hole at s5 takes none, so the batch grows the pool to s16, the
  quad-aligned descriptor groups take s20-s31, and the scratch pair the even pair s18-s19 their alignment left free: 32
  SGPRs, against 30 without the batch, whose descriptor groups start at s16. The check changes no pool."""
  assert tdmStoreWorkspaceFits(_registerCheck(32), 1, ((1, 1),))
  assert not tdmStoreWorkspaceFits(_registerCheck(31), 1, ((1, 1),))
  assert tdmStoreWorkspaceFits(_registerCheck(30), 0, ((1, 1),))
  assert not tdmStoreWorkspaceFits(_registerCheck(30), 1, ((1, 1),))
  writer = _registerCheck(32, maxVgpr=4)
  assert tdmStoreWorkspaceFits(writer, 1, ((4, 1),)) and not tdmStoreWorkspaceFits(writer, 1, ((4, 1), (1, 1)))
  assert writer.sgprPool.size() == 16 and writer.sgprPool.available() == 1 and writer.vgprPool.size() == 0


def test_the_register_check_counts_the_flush_temporaries(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
  """Every TDM store flush of a StreamK kernel, the parallel-reduction copy's, the partial tile's and D's, checks out the
  temporary SGPRs tdmStoreWorkspaceFits counts for a flush, TDM_STORE_FLUSH_SGPRS, in that order."""
  writer = importlib.import_module("tensilelite.KernelWriterAssembly").KernelWriterAssembly
  allocTmpSgpr, calls = writer.allocTmpSgpr, []

  def spy(self, num, alignment=None, tag=None):
    calls.append((tag or "", num, alignment))
    return allocTmpSgpr(self, num, alignment, tag)
  monkeypatch.setattr(writer, "allocTmpSgpr", spy)
  sol, _ = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, StreamK=3)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  for flush in ("TDMStoreInst store ", "TDMStoreInst partials "):
    taken = [(num, alignment) for tag, num, alignment in calls
             if tag.startswith(flush) and tag.endswith(("descriptor group1", "descriptor group0", "temporaries"))]
    assert taken and len(taken) % 3 == 0, (flush, taken)
    assert {tuple(taken[i:i + 3]) for i in range(0, len(taken), 3)} == {TDM_STORE_FLUSH_SGPRS}, (flush, taken)


def test_the_workspace_batch_check_counts_one_element_of_vgprs():
  """Besides tdmStoreLdsBase and the shared column VGPR of the store, the batch of the workspace store of the GSU>1 pass
  needs the VGPRs of one element, the copy of its gwvw accumulators where the store reads them from the VGPR pool: with
  4 VGPRs, 2 of them fit, quad-aligned 4 do not, and without the copy the element needs none."""
  writer = _registerCheck(64, maxVgpr=4)
  writer.states.__dict__.update(laneSGPRCount=1, serializedStore=True, bpeCinternal=4, bpr=4, rpgo=1, rpga=2)
  kernel = {"BufferStore": True, "CompactLoopStore": False, "GroupLoadStore": False,
            "ProblemType": {"UseInitialStridesCD": False, "UseBeta": True}}
  assert tdmStoreWorkspaceBatchFits(writer, kernel, False, 2, 4)
  assert not tdmStoreWorkspaceBatchFits(writer, kernel, False, 4, 4)
  writer.states.serializedStore = False
  assert tdmStoreWorkspaceBatchFits(writer, kernel, False, 4, 4)


@pytest.mark.parametrize("overrides", [{"GlobalSplitU": -1, "GlobalSplitUAlgorithm": "MultipleBuffer"},
                                       {"mi": _MT128, "StreamK": 3}], ids=["gsu_multiple_buffer", "streamk_copy"])
def test_the_workspace_element_vgprs_are_those_the_batch_is_sized_with(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                       monkeypatch, overrides):
  """tdmStoreWorkspaceElementVgprs gives the VGPRs and the alignment of one element that StoreState sizes the batch of
  the workspace store of the GSU>1 pass with, and that store addresses the columns of a row with one VGPR."""
  writerClass = importlib.import_module("tensilelite.KernelWriterAssembly").KernelWriterAssembly
  refine, seen = writerClass.refineOccupancy, []

  def spy(self, *args):
    kernel, atomic, gwvw, ss, edge = args[0], args[1], args[4], args[6], args[8]
    if kernel["_GlobalAccumulation"] == "MultipleBuffer" and not edge and not atomic:
      seen.append(((ss.numVgprsPerElement, ss.align), TDMStoreInstModule.tdmStoreWorkspaceElementVgprs(self, kernel, gwvw),
                   ss.optSingleColVgpr))
    return refine(self, *args)
  monkeypatch.setattr(writerClass, "refineOccupancy", spy)
  args = dict(overrides)
  mi = args.pop("mi", None)
  sol, _ = _emit_asm(gfx1250_iim, assembler, mi=mi, TDMStoreInst=True, **args)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  assert seen and all(actual == counted and single for actual, counted, single in seen), seen


def test_a_workspace_store_whose_registers_do_not_fit_keeps_buffer_store(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                       monkeypatch):
  """Where the registers of its TDM block do not fit, the MB store of a GlobalSplitU=-1 MultipleBuffer kernel keeps its
  buffer_store cascade, and the kernel generates with the final-D store still on the block."""
  args = dict(TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm="MultipleBuffer")
  base, baseAsm = _emit_asm(gfx1250_iim, assembler, **args)
  assert base.get("Valid") and base.get("_TDMStoreWorkspace"), capsys.readouterr().out
  assert not _stores(baseAsm)[("MB", "0")]["stores"] and _stores(baseAsm)[("MB", "0")]["tdm"]
  _noWorkspaceRegisters(monkeypatch)
  sol, asm = _emit_asm(gfx1250_iim, assembler, **args)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace") and asm, capsys.readouterr().out
  stores = _stores(asm)
  assert stores[("MB", "0")]["stores"] and not stores[("MB", "0")]["tdm"], stores[("MB", "0")]
  for beta in "01":
    assert stores[("GSU1", beta)]["tdm"], beta


def test_streamk_workspace_stores_whose_registers_do_not_fit_keep_buffer_store(gp_gfx1250, gfx1250_iim, assembler,
                                                                               capsys, monkeypatch):
  """StreamK 3: where the registers of their TDM blocks do not fit, the parallel-reduction copy keeps its buffer_store
  cascade and the partial tiles their buffer_store to SrdWS, and the kernel generates with D still on the block."""
  _noWorkspaceRegisters(monkeypatch)
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=0, StreamK=3)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace") and asm, capsys.readouterr().out
  copy = _stores(asm)[("MB", "0")]
  assert copy["stores"] and not copy["tdm"], copy
  assert _PARTIAL_STORE.search(asm) and "tensor_store_from_lds" in asm


@pytest.mark.parametrize("tdmInst", [0, 3], ids=["no_tdm_loads", "tdm_loads"])
def test_every_tdm_store_follows_the_lds_noop_atomic(gp_gfx1250, gfx1250_iim, assembler, capsys, tdmInst):
  """On gfx1250 every TDM store of a StreamK kernel, the final D's, the parallel-reduction copy's and each partial
  tile's, follows an LDS no-op atomic that comes after the last DS store ahead of it, so the staging wait before the
  store completes the atomic as well."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=tdmInst, StreamK=3)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  lastStore = lastAtomic = -1
  stores = []
  for index, code in enumerate(raw.split("//")[0].strip() for raw in asm.splitlines()):
    if code.startswith("ds_store"):
      lastStore = index
    elif code.startswith("ds_or_b32"):
      lastAtomic = index
    elif code.startswith("tensor_store_from_lds"):
      stores.append(index)
      assert lastAtomic > lastStore, (index, lastAtomic, lastStore)
  assert len(stores) >= 3 and _PARTIAL_STORE.search(asm) is None, stores


@pytest.mark.parametrize("tdmInst", [0, 3], ids=["no_tdm_loads", "tdm_loads"])
def test_streamk_parallel_reduction_copy_stores_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                     tdmInst):
  """StreamK 3 with TDMStoreInst: the parallel-reduction copy, MB, is one TDM block in place of its cascade, with no
  buffer_store to SrdD left in it; the partial tiles, which store through TDM as well, lie under label_GW_Partials
  outside every block. The next tile reuses the staged LDS, so the copy's flush waits for its store; the tile handoff
  of a persistent kernel of several waves ends with a barrier, with or without TDM loads, so the flush adds none."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=tdmInst, StreamK=3)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  copy = _stores(asm)[("MB", "0")]
  assert len(copy["then"]) == 1 and copy["tdm"] == copy["then"], copy
  assert not copy["nonEdge"] and not copy["buffer"], copy
  wait = _STORE_WAIT.search(asm)
  assert wait, "the copy's flush does not wait for its store"
  assert _FLUSH_BARRIER not in asm


_STORE_WAIT = re.compile(r"^\s*s_wait_tensorcnt\b[^\n]*//\s*wait for the TDM store\s*$", re.M)


def test_partial_tile_store_takes_device_scope():
  """A workgroup on another CU reads the partial tile, so its TDM store takes device scope at least, as the
  buffer_store it replaces does through forceCoherentNonTemporal."""
  mods = tdmStoreCoherentModifiers({"HasTHModifier": True}, {"NonTemporalWS": 0}, "WS")
  assert mods.isStore and mods.scope == CacheScope.SCOPE_DEV


def test_partial_tile_staging_takes_its_vgprs_before_the_batch_is_sized(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                        monkeypatch):
  """The TDM staging of a StreamK partial tile keeps its LDS address VGPRs through every batch. partialsWriteProcedure
  takes them before it sizes the batch from the free VGPRs, as the D store takes tdmStoreLdsBase, so a batch that fills
  the free VGPRs still has room for its last element and the pool does not grow past the VGPR budget."""
  calls = []

  def spy(name):
    original = getattr(RegisterPool, name)

    def wrapped(self, *args, **kwargs):
      if sys._getframe(1).f_code.co_name == "partialsWriteProcedure":
        calls.append(args[1] if name == "checkOut" and len(args) > 1 else name)
      return original(self, *args, **kwargs)
    monkeypatch.setattr(RegisterPool, name, wrapped)

  spy("checkOut")
  spy("availableBlock")
  sol, _ = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, StreamK=3)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  assert "tdmStorePartials" in calls and "availableBlock" in calls, calls
  assert calls.index("tdmStorePartials") < calls.index("availableBlock"), calls


def test_streamk_partial_tiles_store_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """StreamK 3 with TDMStoreInst: each wave stages its part of a partial tile in LDS and stores it with one
  tensor_store_from_lds, so no buffer_store to SrdWS is left, and the store's wait comes before the release fence and
  the barrier that publish the tile. The flag store goes through its own SRD, not SrdWS."""
  off, offAsm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMInst=0, StreamK=3)
  assert off.get("Valid") and _PARTIAL_STORE.search(offAsm), capsys.readouterr().out
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=0, StreamK=3)
  assert sol.get("Valid"), capsys.readouterr().out
  assert not _PARTIAL_STORE.search(asm)
  raw = asm.splitlines()
  lines = list(map(_code, raw))
  publishes = [i for i, line in enumerate(raw) if "store all data before setting flag" in line]
  assert publishes
  for publish in publishes:
    store = max(i for i in range(publish) if lines[i].startswith("tensor_store_from_lds"))
    wait = next(i for i in range(store, publish) if lines[i].startswith("s_wait_tensorcnt"))
    release = next((i for i in range(wait, publish) if lines[i].startswith("global_wb")), publish)
    assert store < wait < release <= publish, (raw[store], raw[wait], raw[publish])


@pytest.mark.parametrize("mpm", [0, 1])
def test_mbsk_slots_keep_buffer_store(gp_gfx1250, gfx1250_iim, assembler, capsys, mpm):
  """Static GlobalSplitU=2 MultipleBufferSingleKernel with TDMStoreInst: the slots keep their buffer_store, which leaves
  them in L2 for the reducing workgroup's read-back, and the kernel carries no _TDMStoreWorkspace; with
  MbskPrefetchMethod 0 the reduced tile of D still goes through the block."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=2,
                       GlobalSplitUAlgorithm="MultipleBufferSingleKernel", MbskPrefetchMethod=mpm)
  assert sol.get("Valid"), capsys.readouterr().out
  assert "_TDMStoreWorkspace" not in sol
  assert _SLOT_STORE.search(asm)
  if mpm == 0:
    assert "tensor_store_from_lds" in asm


# A configuration of every workspace store TDMStoreInst takes, and of the MultipleBufferSingleKernel slots it leaves on
# buffer_store.
_GUARDED = {
  "mb_gsu_dynamic": {"GlobalSplitU": -1},
  "sk3": {"StreamK": 3},
  "sk3_copy_only": {"StreamK": 3, "DebugStreamK": 2},
  "sk4": {"StreamK": 4},
  "sk5": {"StreamK": 5},
  "mbsk_mpm0": {"GlobalSplitU": -1, "GlobalSplitUAlgorithm": "MultipleBufferSingleKernel", "MbskPrefetchMethod": 0},
}


def _normalised(asm):
  """The lines of asm without comments, blank lines or the kernel name, with the labels renamed in order of first
  appearance."""
  labels = {}
  text = re.sub(r"/\*.*?\*/", "", asm, flags=re.S)
  lines = [re.sub(r"\bCijk_\w+", "KERNEL", _code(line)) for line in text.splitlines()]
  return [re.sub(r"\blabel_\w+", lambda m: labels.setdefault(m.group(0), "L%u" % len(labels)), line)
          for line in lines if line]


def _tdmStores(lines):
  return sum("tensor_store_from_lds" in line for line in lines)


@pytest.mark.parametrize("overrides", list(_GUARDED.values()), ids=list(_GUARDED))
def test_tdm_store_inst_changes_the_kernel(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, overrides):
  """TDMStoreInst on stores D through the TDM block, so its kernel always differs from the one with it off by more
  than the TDMSI1 token of the name. Where the kernel takes the workspace writes as well, they change it once more:
  the same solution with every workspace store kept on buffer_store, as a bypass reason keeps them, sits between the
  two. The MultipleBufferSingleKernel slots stay on buffer_store, so there the workspace adds nothing."""
  def kernel(**args):
    sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, **dict(overrides, **args))
    assert sol.get("Valid"), capsys.readouterr().out
    return sol, _normalised(asm)
  _, off = kernel(TDMStoreInst=False)
  sol, on = kernel(TDMStoreInst=True)
  with monkeypatch.context() as patch:
    _noWorkspace(patch)
    _, dOnly = kernel(TDMStoreInst=True)
  assert off != dOnly and _tdmStores(off) == 0 < _tdmStores(dOnly)
  if sol.get("_TDMStoreWorkspace"):
    assert on != dOnly and _tdmStores(on) > _tdmStores(dOnly)
  else:
    assert overrides.get("GlobalSplitUAlgorithm") == "MultipleBufferSingleKernel"
    assert on == dOnly


@pytest.mark.parametrize("swap, mt0, vwb, svw, pads", [
  (True, 128, 4, 4, [0]), (True, 256, 8, 8, [0]), (True, 128, 4, 2, [0]), (True, 208, 4, 1, [0]),
  (True, 128, 2, 1, [0]), (True, 128, 1, 1, [0]),
  (False, 256, 1, 4, [4, 2, 1, 0]), (False, 256, 1, 2, [2, 1, 0]), (False, 256, 2, 8, [2, 1, 0]),
  (False, 256, 8, 8, [2, 1, 0]),
], ids=["swap_vwb4_svw4", "swap_vwb8_svw8", "swap_vwb4_svw2", "swap_mt208_vwb4_svw1", "swap_vwb2_svw1",
        "swap_vwb1_svw1", "no_swap_odd_vwb_16_byte_stores", "no_swap_odd_vwb_8_byte_stores", "no_swap_vwb2",
        "no_swap_vwb8"])
def test_workspace_pads_follow_the_rule_of_the_d_pad(swap, mt0, vwb, svw, pads):
  """The workspace pads are those of tdmStoreLdsPads for 4-byte elements: with SourceSwap a pad only where a lane
  stages at most 2 bytes, which no fp32 lane does, so none; without it 16 bytes at an odd VectorWidthB with 16-byte
  stores, else 8 bytes, with 4 bytes as the fallback."""
  state = _inst(SourceSwap=swap, MacroTile0=mt0, VectorWidthB=vwb, StoreVectorWidth=svw, _TDMStoreWorkspace=True)
  assert tdmStoreWorkspaceLdsPads(state) == tdmStoreLdsPads(state, 4) == pads


def test_no_workspace_pad_without_the_staged_workspace_tile():
  """Only a _TDMStoreWorkspace kernel has a workspace pad, whatever the D pad is."""
  state = _inst(SourceSwap=False, MacroTile0=256, VectorWidthB=1, StoreVectorWidth=4)
  assert tdmStoreLdsPads(state) != [0] and tdmStoreWorkspaceLdsPads(state) == [0]


def test_an_mbsk_compiled_gsua_kernel_pads_the_workspace_tile_of_its_mb_store():
  """The MB store of an AdaptiveGemmGSUA kernel compiled with MultipleBufferSingleKernel stages the workspace tile at a
  pitch, so the tile takes the workspace pads; a MultipleBufferSingleKernel kernel without it never takes
  _TDMStoreWorkspace, so it stages no workspace tile."""
  params = dict(SourceSwap=False, MacroTile0=256, VectorWidthB=1, StoreVectorWidth=4,
                GlobalSplitUAlgorithm="MultipleBufferSingleKernel")
  gsua = _inst(AdaptiveGemmGSUA=1, _TDMStoreWorkspace=True, **params)
  assert tdmStoreWorkspaceLdsPads(gsua) == tdmStoreLdsPads(gsua, 4) == [4, 2, 1, 0]
  mbsk = _inst(AdaptiveGemmGSUA=0, **params)
  assert tdmStoreWorkspaceBypassReason(mbsk) == _MBSK and tdmStoreWorkspaceLdsPads(mbsk) == [0]


def test_workspace_pad_keeps_tile_dim0_within_16_bits():
  """A pad that would take the workspace tile's tile_dim0 past 16 bits is left out."""
  state = lambda mt0: _inst(SourceSwap=False, MacroTile0=mt0, _TDMStoreWorkspace=True)
  assert tdmStoreWorkspaceLdsPads(state(TDM_TILE_DIM_MAX - 2)) == [2, 1, 0]
  assert tdmStoreWorkspaceLdsPads(state(TDM_TILE_DIM_MAX)) == [0]


def test_lds_bytes_hold_the_larger_padded_tile():
  """D and the workspace each have their pitch, and one reservation holds the larger of the two padded tiles."""
  state = {"TDMStoreInst": True, "_TDMStoreWorkspace": True, "MacroTile0": 128, "MacroTile1": 128,
           "NumThreads": 128, "WavefrontSize": 32, "_TDMStoreLdsPad": 8, "_TDMStoreWorkspaceLdsPad": 1,
           "ProblemType": {"DestDataType": DataType("b"), "ComputeDataType": DataType("s")}}
  assert tdmStorePitch(state) == 136 and tdmStorePitch(state, workspace=True) == 129
  assert tdmStoreLdsReservation(state) == tdmStoreWorkspaceLdsBytes(state) == 129 * 128 * 4
  state["_TDMStoreLdsPad"] = 200
  assert tdmStoreLdsReservation(state) == 328 * 128 * 2 > tdmStoreWorkspaceLdsBytes(state)


def test_kernel_name_carries_no_workspace_pad():
  """_TDMStoreWorkspace and its pad are derived, not parameters, so they leave the name of the TDMStoreInst kernel as
  it is."""
  plain, padded = _kernel(1), _kernel(1)
  padded["_TDMStoreWorkspace"] = True
  padded["_TDMStoreWorkspaceLdsPad"] = 4
  assert getKernelNameMin(padded, False) == getKernelNameMin(plain, False)


@pytest.mark.parametrize("name", ["TDMStoreWorkspaceLdsPad", "_TDMStoreWorkspaceLdsPad"])
def test_the_workspace_pad_is_not_a_parameter(name):
  """The workspace pad is derived: a config that sets it is refused with an invalid parameter name."""
  assert name not in validParameters and name not in defaultSolution
  with pytest.raises(Exception, match="Invalid parameter name: %s" % name):
    checkParametersAreValid((name, [4]), validParameters)


def _blockLines(asm, path):
  """The lines of the store blocks of `path` (MB, GSU1, ...), each from its label to the next block or to the end of the
  global write, as _stores delimits them."""
  lines, inside = [], False
  for line in asm.splitlines():
    m = _LABEL.match(line)
    if m:
      inside = m.group(3) == path
    elif _CLOSE.match(line):
      inside = False
    elif inside:
      lines.append(line)
  return lines


def _checkStagedAtPitch(lines, pitch, mt0, bpe=4):
  """The TDM block in `lines` stages at `pitch`: its thread base and every wave's LDS address at that pitch, every
  descriptor with tile0 the pitch and tensor_dim0 clamped to MacroTile0, and every element below 64 KiB at DS offset
  (column * pitch + row) * bpe, 16 bytes further for each later 16-byte store of a wider vector."""
  setups = [_code(line) for line in lines if "* MT0 + pad" in line]
  assert setups and all(int(code.rsplit(",", 1)[1], 0) == pitch for code in setups), setups[:2]
  bases = [_code(line) for line in lines if "its LDS address" in line]
  assert bases and all(int(code.rsplit(",", 1)[1], 0) == pitch * bpe for code in bases), bases[:2]
  tile0 = _descriptorTile0(lines)
  clamps = [_code(line) for line in lines if "pad rows lie outside the tensor" in line]
  assert tile0 and set(tile0) == {pitch} and len(clamps) == len(tile0), (tile0, clamps[:2])
  assert all(re.match(r"s_min_u32 (s\[?\d+\]?), \1, (%u|%s)$" % (mt0, hex(mt0)), clamp) for clamp in clamps), clamps
  staged, pieces = 0, Counter()
  for line in lines:
    m = re.search(r"//.*stage D element \((\d+), (\d+)\)", line)
    if m and _code(line).startswith("ds_store"):
      piece = pieces[m.groups()]
      pieces[m.groups()] += 1
      full = (int(m.group(2)) * pitch + int(m.group(1))) * bpe + 16 * piece
      if full + 16 <= DS_OFFSET_MAX:
        offset = re.search(r"offset:(\d+)", _code(line))
        assert (int(offset.group(1)) if offset else 0) == full, line
        staged += 1
  assert staged


def test_d_and_workspace_tiles_keep_their_own_pitches(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """GlobalSplitU=-1 MultipleBuffer with TDMStoreInst, without SourceSwap: each tile takes the pad of the rule for its
  own elements, so the GSU == 1 branch stages bf16 D and the GSU>1 branch the fp32 workspace at different pitches,
  each block's descriptors following its own, and the reservation holds the larger, padded workspace tile."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=-1)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  mt0, mt1 = sol["MacroTile0"], sol["MacroTile1"]
  dPad, wsPad = sol["_TDMStoreLdsPad"], sol["_TDMStoreWorkspaceLdsPad"]
  assert (dPad, wsPad) == (tdmStoreLdsPads(sol)[0], tdmStoreWorkspaceLdsPads(sol)[0])
  assert 0 < wsPad != dPad > 0
  assert tdmStoreLdsReservation(sol) == tdmStoreWorkspaceLdsBytes(sol) == (mt0 + wsPad) * mt1 * 4
  _checkStagedAtPitch(_blockLines(asm, "MB"), mt0 + wsPad, mt0)
  tile0 = _descriptorTile0(_blockLines(asm, "GSU1"))
  assert tile0 and set(tile0) == {mt0 + dPad}


def test_source_swap_keeps_the_workspace_unpadded(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """With SourceSwap and 8-byte fp32 lanes at a VectorWidthB of 4 (MT128x128, StoreVectorWidth 2) the rule gives the
  workspace tile no pad, as it gives a bf16 D tile none at that VectorWidthB: the GSU>1 branch stages at MacroTile0."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, GlobalSplitU=-1, SourceSwap=True,
                       StoreVectorWidth=2)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  assert sol["VectorWidthB"] == 4 and sol["_TDMStoreWorkspaceLdsPad"] == 0 and sol["_TDMStoreLdsPad"] == 0
  lines = _blockLines(asm, "MB")
  assert set(_descriptorTile0(lines)) == {sol["MacroTile0"]}
  assert not any("pad rows lie outside the tensor" in line for line in lines)


_NO_SWAP_16 = dict(TDMStoreInst=True, GlobalSplitU=-1, VectorWidthA=1, VectorWidthB=1, StoreVectorWidth=4)


def test_source_swap_0_pads_the_workspace_by_16_bytes(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """Without SourceSwap, at an odd VectorWidthB and 16-byte fp32 stores, the workspace takes 16 bytes, 4 elements, per
  column."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, **_NO_SWAP_16)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["VectorWidthB"] == 1 and sol["StoreVectorWidth"] == 4 and sol["_TDMStoreWorkspaceLdsPad"] == 4
  _checkStagedAtPitch(_blockLines(asm, "MB"), sol["MacroTile0"] + 4, sol["MacroTile0"])


def test_streamk_copy_stages_at_the_workspace_pitch(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """StreamK 3 without SourceSwap: the parallel-reduction copy stages at the workspace tile's padded pitch, while the
  partial tiles keep their thread-linear layout, whose lanes are a vector apart."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, StreamK=3)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  pad = sol["_TDMStoreWorkspaceLdsPad"]
  assert pad > 0
  _checkStagedAtPitch(_blockLines(asm, "MB"), sol["MacroTile0"] + pad, sol["MacroTile0"])
  assert "* bytes of a vector" in asm


@pytest.mark.parametrize("pad", [1, 0])
def test_workspace_pad_steps_down_while_the_padded_tile_does_not_fit(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                     pad):
  """Like the D pad, the workspace pad steps down while its padded tile takes the kernel past MaxLDS, down to the
  unpadded tile, rather than reject the kernel; the D tile keeps its pad."""
  args = dict(TDMStoreInst=True, GlobalSplitU=-1)
  base, _ = _emit_asm(gfx1250_iim, assembler, **args)
  assert base.get("Valid") and pad in tdmStoreWorkspaceLdsPads(base)[1:], capsys.readouterr().out
  mt0, mt1 = base["MacroTile0"], base["MacroTile1"]
  lds = base["_TDMStoreLdsOffset"] + (mt0 + pad) * mt1 * 4
  sol, _ = _emit_asm(gfx1250_iim, assembler, MaxLDS=lds, **args)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  assert sol["_TDMStoreWorkspaceLdsPad"] == pad and sol["_TDMStoreLdsPad"] == base["_TDMStoreLdsPad"]
  assert tdmStoreLdsReservation(sol) == (mt0 + pad) * mt1 * 4 and sol["LdsNumBytes"] <= lds


# The notes Solution and the kernel writer print with PrintSolutionRejectionReason on where a workspace write falls back
# to buffer_store or a staged tile steps its pad down.
_NOTE = re.compile(r"^note: (.*)$", re.M)
_KEPT = "TDMStoreInst keeps the workspace writes on buffer_store: "
_STEP = "TDMStoreInst steps %s down from %u to %u: the staged tile at the larger pad passes MaxLDS"
_REGISTERS = "the registers of its TDM block do not fit"


def _noteCase(case, gfx1250_iim, assembler, monkeypatch):
  """(mi, overrides, the notes expected with PrintSolutionRejectionReason on) of a case of
  test_workspace_fallbacks_print_notes_only_with_print_solution_rejection_reason."""
  mb = dict(TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm="MultipleBuffer")
  if case == "data_parallel":
    # A DataParallel kernel writes no workspace, so no fallback of it is noted.
    return None, dict(TDMStoreInst=True, StreamK=3, StreamKForceDPOnly=1), set()
  if case == "vector":
    monkeypatch.setattr(SolutionModule, "tdmStoreWorkspaceVectorBypassReason", lambda state: "kept on buffer_store")
    return None, mb, {_KEPT + "kept on buffer_store"}
  if case == "bypass":
    sb = dict(mb, GlobalSplitUAlgorithm="SingleBuffer")
    return None, sb, {_KEPT + tdmStoreWorkspaceBypassReason(_emit_asm(gfx1250_iim, assembler, **sb)[0])}
  if case == "d_pad":
    # The fp32 D tile at MT256x256 derives the pads 2, 1 and 0 and takes pad 1 with MaxLDS 263168; the fp32 workspace
    # tile, as wide as D's, steps its pad down with it.
    args = dict(TDMStoreInst=True, StoreVectorWidth=8, ProblemType={"DestDataType": "S"})
    base, _ = _emit_asm(gfx1250_iim, assembler, **args)
    sol, _ = _emit_asm(gfx1250_iim, assembler, MaxLDS=263168, **args)
    assert base["_TDMStoreLdsPad"] == 2 and sol["_TDMStoreLdsPad"] == 1, _padStates(base, sol)
    return None, dict(args, MaxLDS=263168), {_STEP % (key, base[key], sol[key])
                                            for key in ("_TDMStoreLdsPad", "_TDMStoreWorkspaceLdsPad")
                                            if key in base and key in sol and base[key] != sol[key]}
  if case == "lds":
    # One byte below the unpadded fp32 workspace tile: its pad steps down to 0, then the tile is dropped.
    base, _ = _emit_asm(gfx1250_iim, assembler, **mb)
    lds = base["_TDMStoreLdsOffset"] + base["MacroTile0"] * base["MacroTile1"] * 4 - 1
    notes = {_KEPT + "the staged workspace tile passes MaxLDS even without a pad"}
    if base["_TDMStoreWorkspaceLdsPad"]:
      notes.add(_STEP % ("_TDMStoreWorkspaceLdsPad", base["_TDMStoreWorkspaceLdsPad"], 0))
    return None, dict(mb, MaxLDS=lds), notes
  if case == "occupancy":
    return _MT128, dict(mb, DepthU=32), {_KEPT + "the staged workspace tile would lower the workgroups per CU that LDS "
                                         "allows"}
  _noWorkspaceRegisters(monkeypatch)
  store = "TDMStoreInst keeps a workspace store on buffer_store: " + _REGISTERS
  if case == "registers":
    return None, mb, {store}
  return _MT128, dict(TDMStoreInst=True, TDMInst=0, StreamK=3), {
    store, "TDMStoreInst keeps a StreamK partial tile on buffer_store: " + _REGISTERS}


def _padStates(*solutions):
  """The validity and the pads of solutions, for an assertion message."""
  return [{key: sol.get(key) for key in ("Valid", "_TDMStoreLdsPad", "_TDMStoreWorkspaceLdsPad")} for sol in solutions]


@pytest.mark.parametrize("case", ["bypass", "data_parallel", "d_pad", "lds", "occupancy", "vector", "registers",
                                  "streamk_registers"])
def test_workspace_fallbacks_print_notes_only_with_print_solution_rejection_reason(gp_gfx1250, gfx1250_iim, assembler,
                                                                                   capsys, monkeypatch, case):
  """With PrintSolutionRejectionReason on, Solution notes the bypass reason of the workspace writes, each step down of
  the workspace or D pad, and the workspace writes LDS, the occupancy guard or the vector check leaves on buffer_store,
  and the kernel writer notes each workspace store and StreamK partial tile the register check leaves there; a
  DataParallel kernel writes no workspace and notes nothing. A note leaves the solution valid; with the switch off
  nothing is printed, and the kernel is the same either way."""
  mi, overrides, expected = _noteCase(case, gfx1250_iim, assembler, monkeypatch)
  emitted = {}
  for printReasons in (True, False):
    capsys.readouterr()
    sol, asm = _emit_asm(gfx1250_iim, assembler, mi=mi, printReasons=printReasons, **overrides)
    out = capsys.readouterr().out
    assert sol.get("Valid") and asm, out
    emitted[printReasons] = (set(_NOTE.findall(out)), _normalised(asm))
  assert emitted[True][0] == expected, emitted[True][0]
  assert not emitted[False][0], emitted[False][0]
  assert emitted[True][1] == emitted[False][1]
