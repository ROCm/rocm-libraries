# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GIR frame contract for the rotating LDS buffers of a TDM main loop.

Emission sites declare which LDS tile an instruction touches and at which buffer
offset, while the memory token they already carry is still current. Action ids are
assigned by finalizeGirContract once the kernel is assembled: codegen deep-copies
modules, and a copy keeps the record of the instruction it was copied from.

A token is the buffer an access names on the path that runs the loop body once, so
the frame phase is how far the real path is from that one. An edge changes it by the
difference between the reads it leaves and the reads it reaches: a branch that skips
reads one rotation further on arrives one behind, and the loop back edge, leaving
toward the exit's reads, arrives one ahead.
"""

import bisect

import rocisa
from rocisa.code import Label
from rocisa.instruction import BranchInstruction, GirActionKind, SSchedulingFence, TensorLoadToLds

from .Components.GirFrame.Recorder import dropTokens
from .Components.GirFrame import Mode as GirFrameMode
from .Components.TDMFuse import liveGroups, tdmStashedMembers, tdmWaveSeparated
# Seam helpers so the contract walk sees through a LogicalLeaf (eager trial path):
# an eager-flipped ds_read / tensor_load is a rocisa.LogicalLeaf, not a rocisa
# Instruction, so a bare isinstance() would skip it and drop its GIR action (the
# lazy path, which converts the whole tree later, keeps it). sched_is_instruction
# counts a leaf as a schedulable instruction; sched_rocisa_view unwraps a leaf to
# the rocisa instruction it stands in for, for concrete-class isinstance checks.
# The setGirActionData / getGirActionData / setMemToken calls below already work on
# a leaf (they forward to the wrapped rocisa inst and mirror onto its logical form).
from .ir import sched_is_instruction, sched_rocisa_view

_LDS_OPERAND = {"A": 0, "B": 1, "MXSA": 2, "MXSB": 3}
_LDS_GENERATION = 0
# Records which prologue path ran, so branches that test the same condition again are
# taken consistently with it: 1 when the PGR2 prologue skipped its second load.
GIR_SINGLE_TILE_GUARD = 1
_GUARD_RING = 2
# Edge sources carry their edge's index in the anchor field until finalizeGirContract.
_EDGE_KEY_BASE = 1 << 40


def girFrameSupports(state, decoupled) -> bool:
  """Whether the frame contract can order this kernel's 3-LDS-buffer main loop.

  Memory tokens name a fixed buffer and cannot follow a 3-buffer rotation, so a kernel
  keeps 3 buffers only when this holds. The contract needs StinkyTofu's O3 pipeline,
  which derives the waits, and the token barrier planner, which strips the barriers
  StinkyTofu fences instead. Tokens equal buffer indices only on the plain rotation, so
  split halves, decoupled sides, the PAP bank bit and sparse metadata are out; MX scales
  rotate with their data tiles and are declared like them. Split-K waves (WaveSplitK)
  reduce through LDS, which the contract does not model. The ring advances
  once per trip only with one emitted loop body. A forced StinkyTofuGirFrameMode hands no
  legacy kernel to this contract (Components/GirFrame/Mode.py).
  """
  problemType = state["ProblemType"]
  return not GirFrameMode.forced() \
    and tuple(state["ISA"]) == (12, 5, 0) \
    and state["_ScheduleIterAlg"] == 0 and state["_StinkyTofuOptLevel"] == 3 \
    and state["PrefetchGlobalRead"] == 2 \
    and state["enableTDMA"] and state["enableTDMB"] \
    and state["NumThreads"] > state["WavefrontSize"] \
    and not state.get("WaveSplitK") \
    and not decoupled and not state["TDMSplit"] \
    and not state["PrefetchAcrossPersistent"] and state["1LDSBuffer"] != 1 \
    and not problemType["Sparse"] \
    and not state["HalfPLR"] and not state["ExpandPointerSwap"] \
    and state["UnrollLoopSwapGlobalReadOrder"] != 1 \
    and not state["DirectToVgprA"] and not state["DirectToVgprB"]


def girFrameApplies(kernel, numLdsBlk, dcpTokenGate) -> bool:
  """Whether this kernel's main-loop LDS ordering comes from the frame contract planted here.

  UseLoopModel exports its own contract (Components/LoopModel attachFrameContract), so its
  kernels never take this one.
  """
  return kernel["TDMPlusLdsBuf"] == 1 and numLdsBlk == 3 \
    and not kernel.get("UseLoopModel", False) \
    and girFrameSupports(kernel, dcpTokenGate)


def _girActive(writer) -> bool:
  # The tail loop resets LDS to buffer 0 and lies outside the region StinkyTofu
  # analyzes, so it keeps its memory tokens.
  states = getattr(writer, "states", None)
  return getattr(states, "useGirFrame", False) and not getattr(states, "inTailLoop", False)


def _access(writer, tc, isWrite, token):
  return {"is_write": isWrite,
          "operand": _LDS_OPERAND[tc],
          "ring": writer.states.numLDSBlk,
          "gen": _LDS_GENERATION,
          "gdelta": token,
          "absolute": -1,
          "cross_agent": writer.states.kernel["NumWaves"] > 1}


def girTdmLoadTiles(kernel, tc):
  """The tiles written by the tensor_load_to_lds that `tc`'s issue site emits.

  On more than one wave a descriptor set's one load moves each live member on that
  member's waves, so it writes every member except those issued after it
  (tdmStashedMembers). One wave and the subtile path keep a load per tensor.
  """
  if not tdmWaveSeparated(kernel) or kernel.get("UseSubtileImpl"):
    return (tc,)
  stashed = tdmStashedMembers(kernel)
  if tc in stashed:
    return (tc,)
  for group in liveGroups(kernel):
    if tc in group:
      return tuple(member for member in group if member not in stashed)
  return (tc,)


def girTagTensorLoads(writer, module, tcs, tokens) -> None:
  """Declare that each tensor_load_to_lds in `module` writes the `tcs` tiles of the token's buffer."""
  if not _girActive(writer):
    return
  assert len(tokens) == 1, "a rotating-buffer TDM load names one buffer, got tokens %s" % tokens
  accesses = [_access(writer, tc, True, tokens[0]) for tc in tcs]
  for item in module.flatitems():
    if isinstance(sched_rocisa_view(item), TensorLoadToLds):
      item.setGirActionData(0, 0, GirActionKind.Tensor, accesses)


def girTagLdsRead(writer, inst, tc, token) -> None:
  """Declare that the ds_read `inst` reads the `tc` tile of the token's buffer."""
  if not _girActive(writer) or tc not in _LDS_OPERAND:
    return
  inst.setGirActionData(0, 0, GirActionKind.Ds, [_access(writer, tc, False, token)])


def girNamesStorage(inst) -> bool:
  """Whether `inst` carries an LDS access declared to the frame contract."""
  data = inst.getGirActionData() if hasattr(inst, "getGirActionData") else None
  return data is not None and len(data["accesses"]) > 0


def girTagBranch(writer, inst, targetLabelName, sets=None, requires=None,
                 fallthroughRequires=None) -> None:
  """Declare `inst` the source of an edge into `targetLabelName` that may change the phase.

  `sets` maps a guard generation to the value the taken edge assigns it; `requires` and
  `fallthroughRequires` map one to the values that let the taken or fall-through edge run.
  """
  if not _girActive(writer):
    return
  writer.girEdges.append({"target": targetLabelName, "sets": sets or {},
                          "requires": requires or {},
                          "fallthroughRequires": fallthroughRequires or {}})
  inst.setGirActionData(0, _EDGE_KEY_BASE + len(writer.girEdges) - 1, GirActionKind.Other, [])


def _insertGuardAnchor(parent, beforeItem, actionId):
  """Insert a GIR guard-anchor scheduling fence before `beforeItem` (or at the end of `parent`)."""
  fence = SSchedulingFence("GIR guard anchor")
  fence.setGirActionData(actionId, actionId, GirActionKind.Other, [])
  if beforeItem is None:
    parent.add(fence)
  else:
    items = list(parent.items())
    items.insert(parent.findIndex(beforeItem), fence)
    parent.setItems(items)


def finalizeGirContract(module, ring, edges):
  """Number every declared action in program order and return the frame contract.

  Every action is its own anchor. An edge record applies where it enters a block, so an
  edge's target label, or its fall-through, is anchored on the first declared action or
  branch in that block (StinkyTofu may drop other instructions, such as the
  expert-scheduling setreg, before the frame analysis runs). When a target or fall-through
  block ends at the next label without any declared action or branch, a scheduling fence
  (`GIR guard anchor`) is inserted into that block so StinkyTofu sees it as its own GIR
  block instead of absorbing it into its predecessor. Each edge source is a branch, the
  last instruction of its block. Returns None when nothing was declared: StinkyTofu
  refuses a contract with no actions.
  """
  targets = {edge["target"] for edge in edges}
  nextId = 1
  readTokens = []
  edgeSources = []
  labelPositions = {}
  labelAnchors = {}
  fallthroughAnchors = {}
  pendingLabels = []
  pendingFallthroughs = []
  for position, item in enumerate(module.flatitems()):
    if not sched_is_instruction(item):
      if isinstance(item, Label):
        if pendingLabels or pendingFallthroughs:
          _insertGuardAnchor(item.parent or module, item, nextId)
          for label in pendingLabels:
            labelAnchors[label] = nextId
          for source in pendingFallthroughs:
            fallthroughAnchors[source] = nextId
          pendingLabels, pendingFallthroughs = [], []
          nextId += 1
        if item.getLabelName() in targets:
          pendingLabels.append(item.getLabelName())
          labelPositions[item.getLabelName()] = position
      continue
    data = item.getGirActionData()
    anchors = (pendingLabels or pendingFallthroughs) \
      and (data is not None or isinstance(sched_rocisa_view(item), BranchInstruction))
    if data is None and not anchors:
      continue
    kind = GirActionKind(data["kind"]) if data else GirActionKind.Other
    accesses = data["accesses"] if data else []
    item.setGirActionData(nextId, nextId, kind, accesses)
    if accesses:
      # The frame graph orders this access now; a static token would add its own edges and waits.
      dropTokens([item])
    if kind == GirActionKind.Ds and not accesses[0]["is_write"]:
      readTokens.append((position, accesses[0]["gdelta"]))
    if anchors:
      for label in pendingLabels:
        labelAnchors[label] = nextId
      for source in pendingFallthroughs:
        fallthroughAnchors[source] = nextId
      pendingLabels, pendingFallthroughs = [], []
    if data and data["anchor_action"] >= _EDGE_KEY_BASE:
      edge = edges[data["anchor_action"] - _EDGE_KEY_BASE]
      edgeSources.append((nextId, position, edge))
      if edge["fallthroughRequires"]:
        pendingFallthroughs.append(nextId)
    nextId += 1
  if (pendingLabels or pendingFallthroughs) and nextId > 1:
    _insertGuardAnchor(module, None, nextId)
    for label in pendingLabels:
      labelAnchors[label] = nextId
    for source in pendingFallthroughs:
      fallthroughAnchors[source] = nextId
    nextId += 1
  if nextId == 1:
    return None

  readPositions = [position for position, _ in readTokens]
  def nextReadToken(position):
    following = bisect.bisect_right(readPositions, position)
    return readTokens[following][1] if following < len(readTokens) else None

  contract = rocisa.GirFrameContract()
  contract.addGeneration(_LDS_GENERATION, ring, 0)
  if any(edge["sets"] or edge["requires"] or edge["fallthroughRequires"] for edge in edges):
    contract.addGeneration(GIR_SINGLE_TILE_GUARD, _GUARD_RING, 0)
  for source, position, edge in edgeSources:
    target = labelAnchors.get(edge["target"])
    if target is not None:
      left = nextReadToken(position)
      reached = nextReadToken(labelPositions[edge["target"]])
      value = (left - reached) % ring if left is not None and reached is not None else 0
      if value:
        contract.addIncoming(target, source, _LDS_GENERATION, value, True)
      for guard, guardValue in edge["sets"].items():
        contract.addIncoming(target, source, guard, guardValue, False)
      for guard, values in edge["requires"].items():
        contract.addRequires(target, source, guard, list(values))
    fallthrough = fallthroughAnchors.get(source)
    if fallthrough is not None:
      for guard, values in edge["fallthroughRequires"].items():
        contract.addRequires(fallthrough, source, guard, list(values))
  return contract
