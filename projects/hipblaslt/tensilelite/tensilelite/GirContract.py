# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GIR frame contract for the rotating LDS buffers of a TDM main loop.

Emission sites declare which LDS tile an instruction touches and at which buffer
offset, while the memory token they already carry is still current. Action ids are
assigned by finalizeGirContract once the kernel is assembled: codegen deep-copies
modules, and a copy keeps the record of the instruction it was copied from.
"""

import rocisa
from rocisa.instruction import GirActionKind, TensorLoadToLds

from .Common.GlobalParameters import globalParameters

_LDS_OPERAND = {"A": 0, "B": 1}
_LDS_GENERATION = 0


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


def finalizeGirContract(module, ring):
  """Number every declared action in program order and return the frame contract.

  Returns None when nothing was declared: StinkyTofu refuses a contract with no actions.
  """
  nextId = 1
  for item in module.flatitems():
    data = item.getGirActionData() if hasattr(item, "getGirActionData") else None
    if data is None:
      continue
    item.setGirActionData(nextId, nextId, GirActionKind(data["kind"]), data["accesses"])
    nextId += 1
  if nextId == 1:
    return None
  contract = rocisa.GirFrameContract()
  contract.addGeneration(_LDS_GENERATION, ring, 0)
  return contract
