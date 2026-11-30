# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for TDMStoreWorkspace: the switch and its default, solution validation and the rejects of every
workspace write it does not cover, the kernel-name token, the store blocks it picks, the LDS it reserves, and the
workspace stores it emits."""

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.Components.TDMStoreInst import TDM_TILE_DIM_MAX, storesWorkspace, tdmStoreBlocks, tdmStoreLdsBytes, \
  tdmStoreRejectReason, tdmStoreSinglePath, tdmStoreWorkspaceRejectReason, tdmStoreWorkspaceVectorRejectReason
from tensilelite.SolutionStructs.Naming import getKernelNameMin

from test_TDMStoreInst import _ADAPTIVE, _VECTOR_WIDTHS, _emit_asm, _kernel, _state, _stores

pytestmark = pytest.mark.unit


def _workspaceState(**overrides):
  """A TDMStoreWorkspace solution of a GlobalSplitU=-1 MultipleBuffer kernel without TDMStoreInst, with `overrides`
  applied."""
  return _state(**dict({"TDMStoreInst": False, "TDMStoreWorkspace": True, "GlobalSplitU": -1}, **overrides))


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


_COMPUTE = "TDMStoreWorkspace requires an fp32 compute type, whose partials the MultipleBuffer workspace holds"
_PERSISTENT = "TDMStoreWorkspace does not support persistent kernels yet: their StreamK partial tiles and " \
  "parallel-reduction copy keep buffer_store"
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
  (_STREAMK, _PERSISTENT),
  (dict(_STREAMK, WorkAssignment="DynamicWorkQueue"), _PERSISTENT),
  ({"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0}, _PERSISTENT),
  ({"GlobalSplitU": 1}, _GSU),
  ({"GlobalSplitU": 0}, _GSU),
  ({"GlobalSplitUAlgorithm": "SingleBuffer"}, _ATOMIC % "SingleBuffer"),
  ({"GlobalSplitUAlgorithm": "AtomicDest"}, _ATOMIC % "AtomicDest"),
  ({"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel"},
   "TDMStoreWorkspace requires GlobalSplitUAlgorithm MultipleBuffer: the MultipleBufferSingleKernel slots keep "
   "buffer_store"),
  ({"AdaptiveGemmGSUA": 1},
   "TDMStoreWorkspace does not support AdaptiveGemmGSUA: its GSU>1 pass also holds the MultipleBufferSingleKernel "
   "store"),
  ({"SuppressNoLoadLoop": True, "TDMInst": 3},
   "TDMStoreWorkspace does not support SuppressNoLoadLoop with TDM loads outside HalfPLR and ReuseAcrossPersistent: "
   "the last PrefetchGlobalRead iterations then zero only the buffer SRD limits, so their tensor_load_to_lds still "
   "read past K"),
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
  {"GlobalSplitU": -1}, {"GlobalSplitU": 2},
], ids=["mb_dynamic", "mb_static"])
def test_accepts_adaptive_gemm(overrides):
  """The workspace store does not depend on AdaptiveGemm, which only shapes the store-width cascade: the MultipleBuffer
  store is one TDM block either way. So TDMStoreWorkspace takes AdaptiveGemm=1."""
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
