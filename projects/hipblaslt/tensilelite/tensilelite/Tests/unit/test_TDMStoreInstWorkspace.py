# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for the workspace writes TDMStoreInst stores through the TDM block: the solutions whose workspace writes
take the block (_TDMStoreWorkspace) and every bypass that keeps them on buffer_store without rejecting the solution,
the store blocks they pick, the LDS they reserve, the SGPR fallback of each store, and the workspace stores they
emit."""

import re
from types import SimpleNamespace

import pytest
from rocisa.enum import CacheScope
from rocisa.register import RegisterPool

from tensilelite import KernelWriterAssembly
from tensilelite.Common.DataType import DataType
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.Components import TDMStoreInst
from tensilelite.Components.TDMStoreInst import storesWorkspace, tdmStoreBlocks, tdmStoreCoherentModifiers, \
  tdmStoreDescriptorFits, tdmStoreLdsBytes, tdmStoreRejectReason, tdmStoreSinglePath, tdmStoreWorkspaceBypassReason, \
  tdmStoreWorkspaceVectorBypassReason

from test_TDMStoreInst import _FLUSH_BARRIER, _MT128, _code, _emit_asm, _state, _stores

pytestmark = pytest.mark.unit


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


_STREAMK = {"TileProcessingStrategy": "StreamK", "GlobalSplitU": 0}


@pytest.mark.parametrize("assignment", ["StaticGrid", "DynamicWorkQueue", "Hybrid"])
@pytest.mark.parametrize("rap", [0, 1])
def test_takes_the_streamk_parallel_reduction_copy(assignment, rap):
  """A non-atomic StreamK kernel writes its parallel-reduction copy as a MultipleBuffer slice, with every work
  assignment and with ReuseAcrossPersistent."""
  state = _inst(**dict(_STREAMK, WorkAssignment=assignment, ReuseAcrossPersistent=rap))
  assert tdmStoreRejectReason(state) is None
  assert tdmStoreWorkspaceBypassReason(state) is None


_COMPUTE = "the TDM block stages fp32 workspace partials only"
_STREAMK_COPY = "the parallel-reduction copy of a StreamK kernel is a MultipleBuffer slice only with " \
  "GlobalSplitUAlgorithm MultipleBuffer and without AdaptiveGemmGSUA"
_ATOMIC = "GlobalSplitUAlgorithm %s adds the GSU slices atomically, and the TDM has no atomic store"
_MBSK = "the MultipleBufferSingleKernel slots keep buffer_store, whose read-back by the reducing workgroup hits in L2"
_SIDE_EFFECTS = "outputs beyond C and D (UseE, Gradient, UseGateResidual or OutputAmaxD) keep the masked edge blocks"


@pytest.mark.parametrize("overrides, reason", [
  ({"DestDataType": DataType("d"), "ComputeDataType": DataType("d")}, _COMPUTE),
  ({"DestDataType": DataType("i"), "ComputeDataType": DataType("i")}, _COMPUTE),
  ({"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0}, "a DataParallel kernel writes no workspace"),
  (dict(_STREAMK, GlobalSplitUAlgorithm="MultipleBufferSingleKernel"), _STREAMK_COPY),
  (dict(_STREAMK, AdaptiveGemmGSUA=1), _STREAMK_COPY),
  (dict(_STREAMK, CompactLoopStore=True),
   "a StreamK kernel with CompactLoopStore stores its partial tiles in a runtime loop"),
  ({"GlobalSplitU": 1}, "a GlobalSplitU=1 kernel writes no workspace"),
  ({"GlobalSplitUAlgorithm": "SingleBuffer"}, _ATOMIC % "SingleBuffer"),
  ({"GlobalSplitUAlgorithm": "AtomicDest"}, _ATOMIC % "AtomicDest"),
  ({"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel"}, _MBSK),
  ({"GlobalSplitU": 2, "GlobalSplitUAlgorithm": "MultipleBufferSingleKernel"}, _MBSK),
  ({"AdaptiveGemmGSUA": 1}, "the GSU>1 pass of AdaptiveGemmGSUA also holds the MultipleBufferSingleKernel store"),
  ({"UseE": True}, _SIDE_EFFECTS),
  ({"Gradient": True}, _SIDE_EFFECTS),
  ({"UseGateResidual": True}, _SIDE_EFFECTS),
  ({"OutputAmaxD": True}, _SIDE_EFFECTS),
])
def test_bypasses_what_it_does_not_cover(overrides, reason):
  """Every workspace write the block does not take keeps buffer_store with the reason, while TDMStoreInst still takes
  the solution: a workspace write never rejects one."""
  state = _inst(**overrides)
  assert tdmStoreRejectReason(state) is None
  assert tdmStoreWorkspaceBypassReason(state) == reason


@pytest.mark.parametrize("svw", [1, 2, 4, 8, 16])
def test_stages_whole_fp32_vectors(svw):
  """fp32 vectors of 4, 8, 16, 32 and 64 bytes, staged as 4-, 8- or 16-byte DS stores or 32-byte pieces."""
  assert tdmStoreWorkspaceVectorBypassReason(_inst(StoreVectorWidth=svw, _TDMStoreWorkspace=True)) is None


@pytest.mark.parametrize("svw", [5, 6, 12])
def test_fp32_vectors_the_staging_does_not_cover_keep_buffer_store(svw):
  """20 and 24 bytes have no DS store, and 48 bytes are not a multiple of 32."""
  assert tdmStoreWorkspaceVectorBypassReason(_inst(StoreVectorWidth=svw, _TDMStoreWorkspace=True)) == \
    "the TDM block stages workspace vectors of 1, 2, 4, 8, 16 or a multiple of 32 bytes, not %u (vector width %u)" \
    % (4 * svw, svw)


def _blocks(inst=True, flag=True, workspace=True, accumulation="MultipleBuffer", atomic=False, edge=True,
            vectorWidths=(8, 1)):
  return tdmStoreBlocks({"TDMStoreInst": inst, "_TDMStoreWorkspace": flag, "_GlobalAccumulation": accumulation,
                         "MbskPrefetchMethod": 0}, edge, atomic, list(vectorWidths), workspace)


def test_picks_every_block_of_the_workspace_store():
  """A _TDMStoreWorkspace kernel sends the whole store-width cascade of its workspace store through the TDM block where
  the kernel writer says the descriptor fits, and only that store: the atomic, partial-tile and
  MultipleBufferSingleKernel stores get no block, and the final-D stores take theirs whatever workspace says."""
  cascade = [8, 4, 2, 1]
  assert _blocks(vectorWidths=cascade) == set(cascade)
  assert _blocks(edge=False, vectorWidths=cascade[:1]) == {8}
  assert _blocks(workspace=False) == set()
  assert _blocks(flag=False) == set()
  assert _blocks(inst=False) == set()
  for accumulation in ("PartialsBuffer", "MultipleBufferSingleKernel", "SingleBuffer"):
    assert _blocks(accumulation=accumulation, atomic=True) == set(), accumulation
  assert _blocks(atomic=True) == set()
  for workspace in (False, True):
    assert _blocks(workspace=workspace, accumulation=None, vectorWidths=cascade) == set(cascade), workspace


@pytest.mark.parametrize("accumulation", [None, "PartialsBuffer", "MultipleBuffer", "MultipleBufferSingleKernel",
                                          "SingleBuffer"])
@pytest.mark.parametrize("atomic", [False, True])
def test_stores_workspace_predicate(accumulation, atomic):
  assert storesWorkspace({"_GlobalAccumulation": accumulation}, atomic) == \
    (not atomic and accumulation == "MultipleBuffer")


@pytest.mark.parametrize("effect", [None, "UseE", "Gradient", "UseGateResidual", "OutputAmaxD"])
def test_single_path_covers_the_workspace_store(effect):
  """tensor_dim bounds the GSU slice like D, so the workspace store with edge blocks goes to generateBetaModules as
  one TDM block, unless the kernel has per-element outputs beyond C and D; where its descriptor does not fit, without
  _TDMStoreWorkspace, and for any other accumulation, the store keeps its cascade."""
  pt = {"UseE": False, "Gradient": False, "UseGateResidual": False, "OutputAmaxD": False}
  if effect:
    pt[effect] = True
  kernel = lambda flag, accumulation="MultipleBuffer": {
    "TDMStoreInst": True, "_TDMStoreWorkspace": flag, "_GlobalAccumulation": accumulation,
    "MbskPrefetchMethod": 0, "ProblemType": pt}
  assert tdmStoreSinglePath(kernel(True), True, False, True) == (effect is None)
  assert not tdmStoreSinglePath(kernel(True), True, False, False)
  assert not tdmStoreSinglePath(kernel(True), False, False, True)
  assert not tdmStoreSinglePath(kernel(True), True, True, True)
  assert not tdmStoreSinglePath(kernel(False), True, False, True)
  for accumulation in ("SingleBuffer", "MultipleBufferSingleKernel"):
    assert not tdmStoreSinglePath(kernel(True, accumulation), True, True, True), accumulation


@pytest.mark.parametrize("inst, flag, dest, bpe", [
  (False, False, "b", 0), (True, False, "b", 2), (True, True, "b", 4), (True, True, "s", 4),
])
def test_lds_bytes_hold_the_wider_staged_tile(inst, flag, dest, bpe):
  """The GSU == 1 and GSU>1 branches never run together, so one reservation of the wider elements serves both."""
  state = {"TDMStoreInst": inst, "_TDMStoreWorkspace": flag, "MacroTile0": 256, "MacroTile1": 128,
           "NumThreads": 128, "WavefrontSize": 32,
           "ProblemType": {"DestDataType": DataType(dest), "ComputeDataType": DataType("s")}}
  assert tdmStoreLdsBytes(state) == 256 * 128 * bpe


def _writer(used, size, maxSgpr=100):
  """A kernel writer whose SGPR pool has `size` registers, the ones in `used` checked out."""
  regs = [SimpleNamespace(status=None if i in used else RegisterPool.Status.Available) for i in range(size)]
  return SimpleNamespace(sgprPool=SimpleNamespace(getPool=lambda: regs),
                         states=SimpleNamespace(regCaps={"MaxSgpr": maxSgpr}))


@pytest.mark.parametrize("used, size, fits", [
  (set(), 96, True),
  (set(range(100)), 100, False),
  (set(range(86)), 86, True),
  (set(range(87)), 87, False),
  (set(range(90)), 100, False),
  (set(range(84)), 100, True),
])
def test_descriptor_fits_takes_its_blocks_together(used, size, fits):
  """The descriptor holds a quad-aligned group of 8, a quad-aligned group of 4 and 2 temporaries at once, so all three
  must fit under MaxSgpr from the pool as it is, the pool growing past its end for the ones it has no room for. With
  86 registers taken they fit exactly, the 8 at 88, the 4 at 96 and the temporaries at 86; with 87 the temporaries no
  longer do. With the last ten registers free the 8 fit at 92 but the 4 not as well; with the last sixteen all three
  fit. The check leaves the pool as it was."""
  writer = _writer(used, size)
  before = [reg.status for reg in writer.sgprPool.getPool()]
  assert tdmStoreDescriptorFits(writer) == fits
  assert [reg.status for reg in writer.sgprPool.getPool()] == before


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


@pytest.mark.parametrize("overrides", [
  {"GlobalSplitUAlgorithm": "SingleBuffer"},
  {"GlobalSplitUAlgorithm": "MultipleBufferSingleKernel", "MbskPrefetchMethod": 0},
], ids=["single_buffer", "mbsk"])
def test_a_bypassed_workspace_keeps_the_solution(gp_gfx1250, gfx1250_iim, assembler, capsys, overrides):
  """A GlobalSplitU=-1 kernel whose workspace writes the block does not take stays valid with TDMStoreInst, without
  _TDMStoreWorkspace, and still stores D through the block."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=-1, **overrides)
  assert sol.get("Valid"), capsys.readouterr().out
  assert "_TDMStoreWorkspace" not in sol
  assert "tensor_store_from_lds" in asm


def test_a_workspace_tile_that_does_not_fit_keeps_buffer_store(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """With MaxLDS one byte below the reservation of the staged fp32 workspace tile, the workspace writes keep
  buffer_store and the kernel reserves the bf16 D tile alone, rather than being rejected."""
  args = dict(TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm="MultipleBuffer")
  base, _ = _emit_asm(gfx1250_iim, assembler, **args)
  assert base.get("Valid") and base.get("_TDMStoreWorkspace"), capsys.readouterr().out
  assert base["LdsNumBytes"] == base["_TDMStoreLdsOffset"] + tdmStoreLdsBytes(base)
  small, asm = _emit_asm(gfx1250_iim, assembler, MaxLDS=base["LdsNumBytes"] - 1, **args)
  assert small.get("Valid"), capsys.readouterr().out
  assert "_TDMStoreWorkspace" not in small and small["LdsNumBytes"] < base["LdsNumBytes"]
  stores = _stores(asm)
  assert stores[("MB", "0")]["buffer"] and not stores[("MB", "0")]["tdm"]
  assert stores[("GSU1", "0")]["tdm"]


def _noDescriptorRoom(monkeypatch):
  """Make every workspace store find no room for its descriptor, as a busy SGPR pool would."""
  monkeypatch.setattr(KernelWriterAssembly, "tdmStoreDescriptorFits", lambda writer: False)
  monkeypatch.setattr(TDMStoreInst, "tdmStoreDescriptorFits", lambda writer: False)


def test_a_descriptor_that_does_not_fit_keeps_buffer_store(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
  """Where the descriptor's SGPRs do not fit, the workspace store keeps its buffer_store cascade, edge blocks
  included, and the partial tiles keep buffer_store, while D still goes through the block."""
  _noDescriptorRoom(monkeypatch)
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=-1,
                       GlobalSplitUAlgorithm="MultipleBuffer")
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  stores = _stores(asm)
  workspace = stores[("MB", "0")]
  assert len(workspace["then"]) > 1 and workspace["buffer"] and not workspace["tdm"], workspace
  assert stores[("GSU1", "0")]["tdm"]
  sk, skAsm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=0, StreamK=3)
  assert sk.get("Valid"), capsys.readouterr().out
  assert re.search(_PARTIAL_STORE, skAsm, re.M)


@pytest.mark.parametrize("tdmInst, fenced", [(0, True), (3, False)], ids=["no_tdm_loads", "tdm_loads"])
def test_streamk_parallel_reduction_copy_stores_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                     tdmInst, fenced):
  """StreamK 3 with TDMStoreInst: the parallel-reduction copy, MB, is one TDM block in place of its cascade, with no
  buffer_store to SrdD left in it; the partial tiles, which store through TDM as well, lie under label_GW_Partials
  outside every block. The next tile reuses the staged LDS, so the copy's flush waits for its store, and it fences
  the staged tile as the persistent tile handoff needs: with TDM loads the handoff ends with a barrier and the flush
  adds none; without them a StaticGrid handoff has none, and the flush keeps its own after the wait."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=tdmInst, StreamK=3)
  assert sol.get("Valid") and sol.get("_TDMStoreWorkspace"), capsys.readouterr().out
  copy = _stores(asm)[("MB", "0")]
  assert len(copy["then"]) == 1 and copy["tdm"] == copy["then"], copy
  assert not copy["nonEdge"] and not copy["buffer"], copy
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
  """StreamK 3 with TDMStoreInst: each wave stages its part of a partial tile in LDS and stores it with one
  tensor_store_from_lds, so no buffer_store to SrdWS is left, and the store's wait comes before the release fence and
  the barrier that publish the tile. The flag store goes through its own SRD, not SrdWS."""
  off, offAsm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMInst=0, StreamK=3)
  assert off.get("Valid") and re.search(_PARTIAL_STORE, offAsm, re.M), capsys.readouterr().out
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=0, StreamK=3)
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


_SLOT_STORE = r"^\s*buffer_store\S* [^\n]*store WS"


@pytest.mark.parametrize("mpm", [0, 1])
def test_mbsk_slots_keep_buffer_store(gp_gfx1250, gfx1250_iim, assembler, capsys, mpm):
  """Static GlobalSplitU=2 MultipleBufferSingleKernel with TDMStoreInst: the slots keep their buffer_store, the
  performance workaround, and the kernel carries no _TDMStoreWorkspace; with MbskPrefetchMethod 0 the reduced tile of
  D still goes through the block."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=2,
                       GlobalSplitUAlgorithm="MultipleBufferSingleKernel", MbskPrefetchMethod=mpm)
  assert sol.get("Valid"), capsys.readouterr().out
  assert "_TDMStoreWorkspace" not in sol
  assert re.search(_SLOT_STORE, asm, re.M)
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
  the same solution with every workspace store kept on buffer_store, as when its descriptor does not fit, sits
  between the two. The MultipleBufferSingleKernel slots stay on buffer_store, so there the workspace adds nothing."""
  def kernel(**args):
    sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, **dict(overrides, **args))
    assert sol.get("Valid"), capsys.readouterr().out
    return sol, _normalised(asm)
  _, off = kernel(TDMStoreInst=False)
  sol, on = kernel(TDMStoreInst=True)
  with monkeypatch.context() as patch:
    _noDescriptorRoom(patch)
    _, dOnly = kernel(TDMStoreInst=True)
  assert off != dOnly and _tdmStores(off) == 0 < _tdmStores(dOnly)
  if sol.get("_TDMStoreWorkspace"):
    assert on != dOnly and _tdmStores(on) > _tdmStores(dOnly)
  else:
    assert overrides.get("GlobalSplitUAlgorithm") == "MultipleBufferSingleKernel"
    assert on == dOnly
