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
from rocisa.instruction import BranchInstruction, GirActionKind, Instruction, TensorLoadToLds

from .Common.GlobalParameters import globalParameters

_LDS_OPERAND = {"A": 0, "B": 1}
_LDS_GENERATION = 0
# Edge sources carry their edge's index in the anchor field until finalizeGirContract.
_EDGE_KEY_BASE = 1 << 40


def girFrameApplies(kernel, version, numLdsBlk, dcpTokenGate) -> bool:
  """Whether this kernel's main-loop LDS ordering comes from the frame contract.

  Only the rotating 3-buffer TDM path qualifies: there each memory token is the index
  of the buffer it names, so a token is also its offset in the rotation. Split halves,
  decoupled per-side tokens and the PAP bank bit number their tokens differently, and
  MX scales and sparse metadata are not tagged yet.
  """
  problemType = kernel["ProblemType"]
  return bool(globalParameters["GirFrameContract"]) \
    and tuple(version) == (12, 5, 0) \
    and kernel.get("_StinkyTofuOptLevel") is not None \
    and kernel["TDMPlusLdsBuf"] == 1 and numLdsBlk == 3 \
    and kernel["enableTDMA"] and kernel["enableTDMB"] \
    and not kernel["TDMSplit"] and not dcpTokenGate \
    and not kernel.get("PrefetchAcrossPersistent") and not kernel["1LDSBuffer"] \
    and not problemType["MXBlockA"] and not problemType["MXBlockB"] \
    and not problemType["Sparse"]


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


def girTagTensorLoads(writer, module, tcs, tokens) -> None:
  """Declare that each tensor_load_to_lds in `module` writes the `tcs` tiles of the token's buffer."""
  if not _girActive(writer):
    return
  assert len(tokens) == 1, "a rotating-buffer TDM load names one buffer, got tokens %s" % tokens
  accesses = [_access(writer, tc, True, tokens[0]) for tc in tcs]
  for item in module.flatitems():
    if isinstance(item, TensorLoadToLds):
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


def girTagBranch(writer, inst, targetLabelName) -> None:
  """Declare `inst` the source of an edge into `targetLabelName` that may change the phase."""
  if not _girActive(writer):
    return
  writer.girEdgeTargets.append(targetLabelName)
  inst.setGirActionData(0, _EDGE_KEY_BASE + len(writer.girEdgeTargets) - 1, GirActionKind.Other, [])


def finalizeGirContract(module, ring, edgeTargets):
  """Number every declared action in program order and return the frame contract.

  Every action is its own anchor. An incoming record applies only where its anchor
  lies in the block the edge enters, so an edge's target label is anchored on the
  first declared action of its block, or failing that on the branch that ends it:
  StinkyTofu may drop other instructions, such as the expert-scheduling setreg,
  before the frame analysis runs. Each edge source is a branch, the last instruction
  of its block. Returns None when nothing was declared: StinkyTofu refuses a contract
  with no actions.
  """
  targets = set(edgeTargets)
  nextId = 1
  readTokens = []
  edgeSources = []
  labelPositions = {}
  labelAnchors = {}
  pendingLabel = None
  for position, item in enumerate(module.flatitems()):
    if not isinstance(item, Instruction):
      if isinstance(item, Label):
        # A label starts a new block, so an anchor not found by now cannot be placed.
        pendingLabel = item.getLabelName() if item.getLabelName() in targets else None
        if pendingLabel is not None:
          labelPositions[pendingLabel] = position
      continue
    data = item.getGirActionData()
    anchorsLabel = pendingLabel is not None and (data is not None or isinstance(item, BranchInstruction))
    if data is None and not anchorsLabel:
      continue
    kind = GirActionKind(data["kind"]) if data else GirActionKind.Other
    accesses = data["accesses"] if data else []
    item.setGirActionData(nextId, nextId, kind, accesses)
    if accesses:
      # The frame graph orders this access now; a static token would add its own edges and waits.
      item.setMemToken(None)
    if kind == GirActionKind.Ds and not accesses[0]["is_write"]:
      readTokens.append((position, accesses[0]["gdelta"]))
    if data and data["anchor_action"] >= _EDGE_KEY_BASE:
      edgeSources.append((nextId, position, edgeTargets[data["anchor_action"] - _EDGE_KEY_BASE]))
    if anchorsLabel:
      labelAnchors[pendingLabel] = nextId
      pendingLabel = None
    nextId += 1
  if nextId == 1:
    return None

  readPositions = [position for position, _ in readTokens]
  def nextReadToken(position):
    following = bisect.bisect_right(readPositions, position)
    return readTokens[following][1] if following < len(readTokens) else None

  contract = rocisa.GirFrameContract()
  contract.addGeneration(_LDS_GENERATION, ring, 0)
  for source, position, target in edgeSources:
    if target not in labelAnchors:
      continue
    left, reached = nextReadToken(position), nextReadToken(labelPositions[target])
    if left is None or reached is None:
      continue
    value = (left - reached) % ring
    if value:
      contract.addIncoming(labelAnchors[target], source, _LDS_GENERATION, value, True)
  return contract
