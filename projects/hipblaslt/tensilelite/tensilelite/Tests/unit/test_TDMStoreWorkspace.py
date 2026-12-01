# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for TDMStoreWorkspace: the switch and its default, solution validation and the rejects of every
workspace write it does not cover, the kernel-name token, the store blocks it picks, the LDS it reserves, and the
workspace stores it emits."""

import re

import pytest
from rocisa.enum import CacheScope

from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.Components.TDMStoreInst import TDM_TILE_DIM_MAX, storesWorkspace, tdmStoreBlocks, \
  tdmStoreCoherentModifiers, tdmStoreLdsBytes, tdmStoreRejectReason, tdmStoreSinglePath, \
  tdmStoreWorkspaceRejectReason, tdmStoreWorkspaceVectorRejectReason
from tensilelite.SolutionStructs.Naming import getKernelNameMin

from test_TDMStoreInst import _ADAPTIVE, _FLUSH_BARRIER, _MT128, _VECTOR_WIDTHS, _code, _emit_asm, _kernel, _state, \
  _stores

pytestmark = pytest.mark.unit


def _workspaceState(**overrides):
  """A TDMStoreWorkspace solution of a GlobalSplitU=-1 MultipleBuffer kernel without TDMStoreInst, with `overrides`
  applied."""
  return _state(**dict({"TDMStoreInst": False, "TDMStoreWorkspace": True, "GlobalSplitU": -1, "BufferStore": True},
                       **overrides))


def test_the_switch_is_a_default_off_bool():
  """TDMStoreWorkspace is False or True only, and off by default, so no shipped solution changes."""
  assert validParameters["TDMStoreWorkspace"] == [False, True]
  # bool == int in python, and the validator keys on type(), so the type is what has to be pinned.
  assert [type(v) for v in validParameters["TDMStoreWorkspace"]] == [bool, bool]
  assert defaultSolution["TDMStoreWorkspace"] is False


def test_disabled_is_not_validated():
  assert tdmStoreWorkspaceRejectReason(_workspaceState(TDMStoreWorkspace=False, GlobalSplitU=1,
                                                       GlobalSplitUAlgorithm="SingleBuffer")) is None
  assert tdmStoreWorkspaceVectorRejectReason(_workspaceState(TDMStoreWorkspace=False, StoreVectorWidth=6)) is None


@pytest.mark.parametrize("gsu", [-1, 2, 8])
@pytest.mark.parametrize("dest, hpa", [("b", True), ("h", True), ("s", False)])
def test_accepts_the_gsu_multiple_buffer_workspace(gsu, dest, hpa):
  """The GSU>1 pass of a non-persistent MultipleBuffer kernel, GlobalSplitU=-1 or static, for a D of any type the
  fp32 compute type writes."""
  state = _workspaceState(GlobalSplitU=gsu, DestDataType=DataType(dest), HighPrecisionAccumulate=hpa)
  assert tdmStoreWorkspaceRejectReason(state) is None


def test_independent_of_tdm_store_inst():
  """With GlobalSplitU=-1 both switches hold: TDMStoreInst covers the GSU == 1 branch and TDMStoreWorkspace the GSU>1
  branch of the same kernel."""
  state = _workspaceState(TDMStoreInst=True)
  assert tdmStoreRejectReason(state) is None
  assert tdmStoreWorkspaceRejectReason(state) is None


@pytest.mark.parametrize("assignment", ["StaticGrid", "DynamicWorkQueue", "Hybrid"])
@pytest.mark.parametrize("rap", [0, 1])
def test_accepts_the_streamk_parallel_reduction_copy(assignment, rap):
  """A non-atomic StreamK kernel writes its parallel-reduction copy as a MultipleBuffer slice, with every work
  assignment and with ReuseAcrossPersistent."""
  state = _workspaceState(**dict(_STREAMK, WorkAssignment=assignment, ReuseAcrossPersistent=rap))
  assert tdmStoreWorkspaceRejectReason(state) is None


_COMPUTE = "TDMStoreWorkspace requires an fp32 compute type, whose partials the MultipleBuffer workspace holds"
_DATA_PARALLEL = "TDMStoreWorkspace requires a workspace write, which a DataParallel kernel does not have"
_STREAMK_COPY = "TDMStoreWorkspace requires GlobalSplitUAlgorithm MultipleBuffer without AdaptiveGemmGSUA in a " \
  "StreamK kernel, whose parallel-reduction copy it stores as a MultipleBuffer slice"
_GSU = "TDMStoreWorkspace requires GlobalSplitU=-1 or > 1, whose GSU>1 pass writes the workspace"
_ATOMIC = "TDMStoreWorkspace does not support GlobalSplitUAlgorithm %s: it adds the GSU slices atomically, and the " \
  "TDM has no atomic store"
_SIDE_EFFECTS = "TDMStoreWorkspace does not support outputs beyond C and D: UseE, Gradient, UseGateResidual or OutputAmaxD"
_TILE = "TDMStoreWorkspace requires the staged tile's tile_dim0 (data_size units) and tile_dim1 (columns per wave) " \
  "to fit 16 bits"
_STREAMK = {"TileProcessingStrategy": "StreamK", "GlobalSplitU": 0}


@pytest.mark.parametrize("overrides, reason", [
  ({"ComputeDataType": DataType("h")}, _COMPUTE),
  ({"DestDataType": DataType("i"), "ComputeDataType": DataType("i")}, _COMPUTE),
  (dict(_STREAMK, PrefetchAcrossPersistent=1),
   "TDMStoreWorkspace does not support PrefetchAcrossPersistent: the tensor operations of a wave complete in order, "
   "so the wait for the workspace store would also wait for the next tile's prefetch"),
  (dict(_STREAMK, StreamKAtomic=1),
   "TDMStoreWorkspace does not support StreamKAtomic: the kernel adds its tiles to D atomically, and the TDM has no "
   "atomic store"),
  ({"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0}, _DATA_PARALLEL),
  (dict(_STREAMK, GlobalSplitUAlgorithm="MultipleBufferSingleKernel"), _STREAMK_COPY),
  (dict(_STREAMK, AdaptiveGemmGSUA=1), _STREAMK_COPY),
  (dict(_STREAMK, CompactLoopStore=True),
   "TDMStoreWorkspace does not support CompactLoopStore in a StreamK kernel, which stores its partial tiles in a "
   "runtime loop"),
  ({"GlobalSplitU": 1}, _GSU),
  ({"GlobalSplitU": 0}, _GSU),
  ({"GlobalSplitUAlgorithm": "SingleBuffer"}, _ATOMIC % "SingleBuffer"),
  ({"GlobalSplitUAlgorithm": "AtomicDest"}, _ATOMIC % "AtomicDest"),
  ({"AdaptiveGemmGSUA": 1},
   "TDMStoreWorkspace does not support AdaptiveGemmGSUA: its GSU>1 pass picks the MultipleBuffer or the "
   "MultipleBufferSingleKernel store at run time"),
  ({"SuppressNoLoadLoop": True, "TDMInst": 3},
   "TDMStoreWorkspace does not support SuppressNoLoadLoop with TDM loads outside HalfPLR and ReuseAcrossPersistent: "
   "the last PrefetchGlobalRead iterations then zero only the buffer SRD limits, so their tensor_load_to_lds still "
   "read past K"),
  ({"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel", "AdaptiveGemmGSUA": 1},
   "TDMStoreWorkspace does not support AdaptiveGemmGSUA: its GSU>1 pass picks the MultipleBuffer or the "
   "MultipleBufferSingleKernel store at run time"),
  ({"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel", "BufferStore": False},
   "TDMStoreWorkspace requires BufferStore for the MultipleBufferSingleKernel slots, whose TDM address comes from SrdD"),
  ({"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel", "StoreRemapVectorWidth": 4},
   "TDMStoreWorkspace does not support StoreRemapVectorWidth with MultipleBufferSingleKernel, which remaps its slot "
   "stores through LDS"),
  ({"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel", "CompactLoopStore": True},
   "TDMStoreWorkspace does not support CompactLoopStore with MultipleBufferSingleKernel, which stores its slots in a "
   "runtime loop"),
  ({"UseSubtileImpl": True}, "TDMStoreWorkspace does not support UseSubtileImpl"),
  ({"FusedA2A": "GemmA2A"}, "TDMStoreWorkspace does not support FusedA2A"),
  ({"OutputPeerD": True}, "TDMStoreWorkspace does not support OutputPeerD"),
  ({"UseE": True}, _SIDE_EFFECTS),
  ({"Gradient": True}, _SIDE_EFFECTS),
  ({"UseGateResidual": True}, _SIDE_EFFECTS),
  ({"OutputAmaxD": True}, _SIDE_EFFECTS),
  ({"PackedC0IndicesX": [0, 2]}, "TDMStoreWorkspace requires one free index per operand, not packed free indices"),
  ({"MacroTile0": TDM_TILE_DIM_MAX + 1}, _TILE),
  ({"MacroTile1": 4 * TDM_TILE_DIM_MAX + 1}, _TILE),
])
def test_rejects_what_it_does_not_cover(overrides, reason):
  """Every workspace write that TDMStoreWorkspace does not cover keeps buffer_store; a solution with the switch on and
  no covered write is rejected with the reason, never silently left on buffer_store."""
  assert tdmStoreWorkspaceRejectReason(_workspaceState(**overrides)) == reason


@pytest.mark.parametrize("overrides", [
  {"GlobalSplitU": -1}, {"GlobalSplitU": 2}, {"GlobalSplitU": 2, "GlobalSplitUAlgorithm": "MultipleBufferSingleKernel"},
  _STREAMK,
], ids=["mb_dynamic", "mb_static", "mbsk", "streamk"])
def test_accepts_adaptive_gemm(overrides):
  """The workspace stores do not depend on AdaptiveGemm, which only shapes the store-width cascade: the MultipleBuffer
  store and the StreamK copy are one TDM block either way, and the MultipleBufferSingleKernel slots and the StreamK
  partial tiles have emitters of their own. So TDMStoreWorkspace takes AdaptiveGemm=1."""
  assert tdmStoreWorkspaceRejectReason(_workspaceState(AdaptiveGemm=1, **overrides)) is None


def test_adaptive_gemm_with_tdm_store_inst_keeps_the_tdm_store_inst_reject():
  """With TDMStoreInst on as well, AdaptiveGemm=1 is still rejected, with the TDMStoreInst reason: under its single TDM
  path the final-D store would be the same for either AdaptiveGemm. TDMStoreWorkspace alone takes it."""
  state = _workspaceState(TDMStoreInst=True, AdaptiveGemm=1)
  assert tdmStoreWorkspaceRejectReason(state) is None
  assert tdmStoreRejectReason(state) == _ADAPTIVE


@pytest.mark.parametrize("svw", [1, 2, 4, 8, 16])
def test_stages_whole_fp32_vectors(svw):
  """fp32 vectors of 4, 8, 16, 32 and 64 bytes, staged as 4-, 8- or 16-byte DS stores or 32-byte pieces."""
  assert tdmStoreWorkspaceVectorRejectReason(_workspaceState(StoreVectorWidth=svw)) is None


@pytest.mark.parametrize("svw", [5, 6, 12])
def test_rejects_fp32_vectors_the_staging_does_not_cover(svw):
  """20 and 24 bytes have no DS store, and 48 bytes are not a multiple of 32."""
  assert tdmStoreWorkspaceVectorRejectReason(_workspaceState(StoreVectorWidth=svw)) == \
    "TDMStoreWorkspace requires workspace vectors of 1, 2, 4, 8, 16 or a multiple of 32 bytes, not %u " \
    "(vector width %u)" % (4 * svw, svw)


def _blocks(inst=False, workspace=True, accumulation="MultipleBuffer", atomic=False, edge=True, vectorWidths=(8, 1)):
  return tdmStoreBlocks({"TDMStoreInst": inst, "TDMStoreWorkspace": workspace, "_GlobalAccumulation": accumulation,
                         "MbskPrefetchMethod": 0}, edge, atomic, list(vectorWidths))


def test_the_switch_picks_every_block_of_the_workspace_store():
  """TDMStoreWorkspace sends the whole store-width cascade of the workspace store through the TDM block, and only
  that store: the final-D stores stay with TDMStoreInst, and the atomic, partial-tile and MultipleBufferSingleKernel
  stores get no block from tdmStoreBlocks."""
  cascade = [8, 4, 2, 1]
  assert _blocks(vectorWidths=cascade) == set(cascade)
  assert _blocks(edge=False, vectorWidths=cascade[:1]) == {8}
  assert _blocks(workspace=False) == set()
  assert _blocks(inst=True, workspace=False) == set()
  for accumulation in (None, "PartialsBuffer", "MultipleBufferSingleKernel", "SingleBuffer"):
    assert _blocks(accumulation=accumulation) == set(), accumulation
  assert _blocks(atomic=True) == set()


@pytest.mark.parametrize("accumulation", [None, "PartialsBuffer", "MultipleBuffer", "MultipleBufferSingleKernel",
                                          "SingleBuffer"])
@pytest.mark.parametrize("atomic", [False, True])
def test_stores_workspace_predicate(accumulation, atomic):
  assert storesWorkspace({"_GlobalAccumulation": accumulation}, atomic) == \
    (not atomic and accumulation == "MultipleBuffer")


@pytest.mark.parametrize("effect", [None, "UseE", "Gradient", "UseGateResidual", "OutputAmaxD"])
def test_single_path_covers_the_workspace_store(effect):
  """tensor_dim bounds the GSU slice like D, so the workspace store with edge blocks goes to generateBetaModules as
  one TDM block, unless the kernel has per-element outputs beyond C and D; without TDMStoreWorkspace, and for any
  other accumulation, the store keeps its cascade."""
  pt = {"UseE": False, "Gradient": False, "UseGateResidual": False, "OutputAmaxD": False}
  if effect:
    pt[effect] = True
  kernel = lambda workspace, accumulation="MultipleBuffer": {
    "TDMStoreInst": False, "TDMStoreWorkspace": workspace, "_GlobalAccumulation": accumulation,
    "MbskPrefetchMethod": 0, "ProblemType": pt}
  assert tdmStoreSinglePath(kernel(True), True, False) == (effect is None)
  assert not tdmStoreSinglePath(kernel(True), False, False)
  assert not tdmStoreSinglePath(kernel(True), True, True)
  assert not tdmStoreSinglePath(kernel(False), True, False)
  for accumulation in ("SingleBuffer", "PartialsBuffer", "MultipleBufferSingleKernel"):
    assert not tdmStoreSinglePath(kernel(True, accumulation), True, False), accumulation


@pytest.mark.parametrize("inst, workspace, dest, bpe", [
  (False, False, "b", 0), (True, False, "b", 2), (False, True, "b", 4), (True, True, "b", 4), (True, True, "s", 4),
])
def test_lds_bytes_hold_the_wider_staged_tile(inst, workspace, dest, bpe):
  """The GSU == 1 and GSU>1 branches never run together, so one reservation of the wider elements serves both."""
  state = {"TDMStoreInst": inst, "TDMStoreWorkspace": workspace, "MacroTile0": 256, "MacroTile1": 128,
           "NumThreads": 128, "WavefrontSize": 32,
           "ProblemType": {"DestDataType": DataType(dest), "ComputeDataType": DataType("s")}}
  assert tdmStoreLdsBytes(state) == 256 * 128 * bpe


def test_kernel_name_token_only_when_enabled():
  """TDMStoreWorkspace=False keeps every existing kernel name; True adds the TDMSW1 token, which stays apart from the
  TDMSI1 of TDMStoreInst."""
  off = getKernelNameMin(_kernel(0), False)
  on = _kernel(0)
  on["TDMStoreWorkspace"] = True
  on = getKernelNameMin(on, False)
  assert "TDMSW" not in off
  assert on.replace("_TDMSW1", "", 1) == off
  both = _kernel(1)
  both["TDMStoreWorkspace"] = True
  both = getKernelNameMin(both, False)
  assert "_TDMSI1_" in both and "_TDMSW1" in both


def test_dynamic_gsu_stores_the_workspace_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """GlobalSplitU=-1 MultipleBuffer with TDMStoreWorkspace alone: the workspace store of the GSU>1 branch, MB, is one
  TDM block of the store vector width in place of its cascade, with no buffer_store to SrdD left in it, and the
  final-D stores of the GSU == 1 branch and of the OptNLL keep buffer_store."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreWorkspace=True, GlobalSplitU=-1,
                       GlobalSplitUAlgorithm="MultipleBuffer")
  assert sol.get("Valid"), capsys.readouterr().out
  stores = _stores(asm)
  workspace = stores[("MB", "0")]
  assert len(workspace["then"]) == 1 and workspace["tdm"] == workspace["then"], workspace
  assert not workspace["nonEdge"] and not workspace["buffer"], workspace
  for path, block in stores.items():
    if path != ("MB", "0"):
      assert not block["tdm"] and not block["nonEdgeTdm"], path
  assert stores[("GSU1", "0")]["buffer"]
  assert len(workspace["tdm"]) == asm.count("tensor_store_from_lds ")


def test_solution_rejects_with_the_reason(gp_gfx1250, gfx1250_iim, assembler, capsys):
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreWorkspace=True)
  assert not sol.get("Valid") and asm is None
  assert _GSU in capsys.readouterr().out


@pytest.mark.parametrize("tdmInst, fenced", [(0, True), (3, False)], ids=["no_tdm_loads", "tdm_loads"])
def test_streamk_parallel_reduction_copy_stores_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                     tdmInst, fenced):
  """StreamK 3 with TDMStoreWorkspace alone: the parallel-reduction copy, MB, is one TDM block in place of its cascade,
  with no buffer_store to SrdD left in it, and no other store block goes through the TDM block; the partial tiles,
  which store through TDM as well, lie under label_GW_Partials outside every block. The next tile reuses the staged
  LDS, so the copy's flush waits for its store, and it fences the staged tile as the persistent tile handoff needs:
  with TDM loads the handoff ends with a barrier and the flush adds none; without them a StaticGrid handoff has none,
  and the flush keeps its own after the wait."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreWorkspace=True, TDMInst=tdmInst, StreamK=3)
  assert sol.get("Valid"), capsys.readouterr().out
  stores = _stores(asm)
  copy = stores[("MB", "0")]
  assert len(copy["then"]) == 1 and copy["tdm"] == copy["then"], copy
  assert not copy["nonEdge"] and not copy["buffer"], copy
  for path, block in stores.items():
    if path != ("MB", "0"):
      assert not block["tdm"] and not block["nonEdgeTdm"], path
  wait = _STORE_WAIT.search(asm)
  assert wait, "the copy's flush does not wait for its store"
  assert (_FLUSH_BARRIER in asm) == fenced
  if fenced:
    assert wait.start() < asm.index(_FLUSH_BARRIER)


_STORE_WAIT = re.compile(r"^\s*s_wait_tensorcnt\b[^\n]*//\s*wait for the TDM store\s*$", re.M)


def test_partial_tile_store_takes_device_scope():
  """A workgroup on another CU reads the partial tile, so its TDM store takes device scope at least, as the
  buffer_store it replaces does through forceCoherentNonTemporal."""
  mods = tdmStoreCoherentModifiers({"HasTHModifier": True}, {"NonTemporalWS": 0}, "WS")
  assert mods.isStore and mods.scope == CacheScope.SCOPE_DEV


_PARTIAL_STORE = r"^\s*buffer_store\S* [^\n]*sgprSrdWS"


def test_streamk_partial_tiles_store_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """StreamK 3 with TDMStoreWorkspace: each wave stages its part of a partial tile in LDS and stores it with one
  tensor_store_from_lds, so no buffer_store to SrdWS is left, and the store's wait comes before the release fence and
  the barrier that publish the tile. The flag store goes through its own SRD, not SrdWS."""
  off, offAsm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMInst=0, StreamK=3)
  assert off.get("Valid") and re.search(_PARTIAL_STORE, offAsm, re.M), capsys.readouterr().out
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreWorkspace=True, TDMInst=0, StreamK=3)
  assert sol.get("Valid"), capsys.readouterr().out
  assert not re.search(_PARTIAL_STORE, asm, re.M)
  raw = asm.splitlines()
  lines = list(map(_code, raw))
  publishes = [i for i, line in enumerate(raw) if "store all data before setting flag" in line]
  assert publishes
  for publish in publishes:
    store = max(i for i in range(publish) if lines[i].startswith("tensor_store_from_lds"))
    wait = next(i for i in range(store, publish) if lines[i].startswith("s_wait_tensorcnt"))
    release = next((i for i in range(wait, publish) if lines[i].startswith("global_wb")), publish)
    assert store < wait < release <= publish, (raw[store], raw[wait], raw[publish])


@pytest.mark.parametrize("gsu", [-1, 2])
@pytest.mark.parametrize("mpm", [0, 1])
def test_accepts_the_mbsk_slots(gsu, mpm):
  """A MultipleBufferSingleKernel kernel with buffer stores writes thread-linear slots, which TDMStoreWorkspace stages
  and stores per wave, with either MbskPrefetchMethod."""
  state = _workspaceState(GlobalSplitU=gsu, GlobalSplitUAlgorithm="MultipleBufferSingleKernel", MbskPrefetchMethod=mpm)
  assert tdmStoreWorkspaceRejectReason(state) is None


_SLOT_STORE = r"^\s*buffer_store\S* [^\n]*store WS"


@pytest.mark.parametrize("mpm", [0, 1])
def test_mbsk_slots_store_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys, mpm):
  """Static GlobalSplitU=2 MultipleBufferSingleKernel with TDMStoreWorkspace: each wave stages its part of the slot in
  LDS and stores it with one tensor_store_from_lds, so no buffer_store of the slot is left, and the store's wait comes
  before every later flat_atomic_dec of the synchronizer, whose waitAll does not wait for TENSORcnt."""
  params = dict(GlobalSplitU=2, GlobalSplitUAlgorithm="MultipleBufferSingleKernel", MbskPrefetchMethod=mpm)
  off, offAsm = _emit_asm(gfx1250_iim, assembler, **params)
  assert off.get("Valid") and re.search(_SLOT_STORE, offAsm, re.M), capsys.readouterr().out
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreWorkspace=True, **params)
  assert sol.get("Valid"), capsys.readouterr().out
  assert not re.search(_SLOT_STORE, asm, re.M)
  raw = asm.splitlines()
  lines = list(map(_code, raw))
  stores = [i for i, line in enumerate(lines) if line.startswith("tensor_store_from_lds")]
  assert stores
  decs = [i for i, line in enumerate(lines) if line.startswith("flat_atomic_dec") and i > stores[0]]
  assert decs
  for dec in decs:
    store = max(i for i in stores if i < dec)
    wait = next(i for i in range(store, dec) if lines[i].startswith("s_wait_tensorcnt"))
    assert store < wait < dec, (raw[store], raw[dec])


def test_adaptive_gemm_keeps_the_workspace_store_one_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """GlobalSplitU=-1 MultipleBuffer with TDMStoreWorkspace alone and AdaptiveGemm=1: the workspace store of the GSU>1
  branch, MB, is one TDM block of the store vector width, as with AdaptiveGemm=0, while the final-D store of the
  GSU == 1 branch keeps the cascade of every vector width that AdaptiveGemm=1 builds, with buffer_store."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreWorkspace=True, AdaptiveGemm=1, GlobalSplitU=-1,
                       GlobalSplitUAlgorithm="MultipleBuffer")
  assert sol.get("Valid"), capsys.readouterr().out
  stores = _stores(asm)
  workspace = stores[("MB", "0")]
  assert len(workspace["then"]) == 1 and workspace["tdm"] == workspace["then"], workspace
  assert not workspace["nonEdge"] and not workspace["buffer"], workspace
  assert len(workspace["tdm"]) == asm.count("tensor_store_from_lds ")
  for beta in "01":
    direct = stores[("GSU1", beta)]
    assert sorted(direct["then"], reverse=True) == list(_VECTOR_WIDTHS[1]) and not direct["tdm"], (beta, direct)
    assert direct["buffer"], (beta, direct)
