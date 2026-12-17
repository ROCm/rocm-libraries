# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Exact vmcnt waits for a direct-to-VGPR operand.

The A operand of a DirectToVgprA kernel is filled by plain buffer loads into the
registers its MFMAs read, so the wait ahead of an MFMA has to retire exactly the
loads that fill those registers and no more.  The loads share one in-order vmcnt
counter with the B and scale loads that go to LDS, and the scheduler interleaves
the loads of different tensors inside a slot, so the order that matters only
exists on the final instruction stream.  The logical schedule therefore tags
each A wait (SWaitCntEx.isDtvA) with a full drain, and this module replaces the
drain with the count that covers the MFMAs behind it.

vmcnt(N) guarantees that a load followed by at most N later loads has retired.
The count of a wait is the fewest loads issued after the latest producer of the
registers its MFMAs read, over every path that can reach the wait.  Only loads
are counted: a store in flight makes the real count larger, which keeps more
ops in flight than assumed on the producer's side but never fewer, whereas
counting an op that is not issued would be a race.
"""

import re
from typing import Collection, Dict, List, Tuple

from rocisa.code import Label
from .InstructionPredicates import _bodyLeaves, _isMfma, _isVmemLoad, _isWaitCnt
from .LogicalScheduler import UnschedulableKernelError
from .SubtileLgkmWait import _vgprIndices

# vmcnt has six bits, so a wait can leave at most 63 loads in flight.
MAX_VMCNT = 63

_REGION_NAME = re.compile(r"^(PRELOOP|MAINLOOP_C\d+|NGLLFirst_C\d+|NGLL_C\d+(_INIT)?|NLL_C\d+(_FUSED)?)$")

# The stages whose PostLoopStoreInNll kernel has a second arm next to the plain one, and the arm's name suffix.
# The owner's NGLL arm only adds VALU; the fused NLL arm also holds the D store behind it.
_FUSED_ARM_SUFFIX = {"NGLL": "_INIT", "NLL": "_FUSED"}


def fusedArmName(stage: str, copy: int) -> str:
  """The region name of the fused-store arm of stage (NGLL or NLL) after a copy-<copy> exit."""
  return f"{stage}_C{copy}{_FUSED_ARM_SUFFIX[stage]}"


def isRegionBody(name: str) -> bool:
  """Whether name is a region the direct-to-VGPR waits are resolved in."""
  return _REGION_NAME.match(name) is not None


def isDtvWait(inst) -> bool:
  return _isWaitCnt(inst) and getattr(inst, "isDtvA", False)


def flattenBody(module) -> list:
  """The instructions of a region module in order."""
  return [inst for _container, inst in _bodyLeaves(module)]


def loadFreeStages(pgr: int) -> Tuple[str, ...]:
  """The bodies, in run order, that follow a loop exit and issue no global loads.

  The loop exits when pgr macro tiles are still to consume.  Each stage consumes
  one of them, and the last is always the NLL.  PGR 3 has two NGLL bodies, the
  first of which still has the loads of the next macro tile in flight.
  """
  return {1: ("NLL",), 2: ("NGLL", "NLL"), 3: ("NGLLFirst", "NGLL", "NLL")}[pgr]


def preloopSkipSegments(pgr: int) -> Dict[str, str]:
  """{segment name: label of the skip that ends it} of the preloop, by the region a skip enters.

  From PGR 2 the preloop issues the loads of the first macro tile, skips to the
  NLL when the loop runs once, issues the second tile's loads and skips to the
  NGLL when it runs twice; PGR 3 issues a third tile and skips to the first NGLL
  body when it runs three times.  A path that takes a skip stops there, so the
  loads behind the branch are not issued and must not be counted.
  """
  if pgr < 2:
    return {}
  stages = loadFreeStages(pgr)
  return {f"PRELOOP@{stage}": f"SkipTo{stage}" for stage in reversed(stages)}


def preloopEntry(pgr: int, stage: str) -> str:
  """The preloop region a skip to stage runs: the whole preloop at PGR 1, which has no skip segment."""
  return f"PRELOOP@{stage}" if pgr >= 2 else "PRELOOP"


def _isLongBranch(inst) -> bool:
  """Whether inst is the s_setpc_b64 that ends a 32-bit branch (PostLoopStoreInNll kernels use them)."""
  return bool(getattr(inst, "longBranchLabel", ""))


def _isBranchTo(inst, target: str) -> bool:
  if _isLongBranch(inst):
    return inst.longBranchLabel == target
  return "Branch" in type(inst).__name__ and getattr(inst, "labelName", None) == target


def truncateAfterBranch(body: list, labelName: str) -> list:
  """The instructions of body up to and including its one branch to label_<labelName>."""
  target = Label(labelName, "").getLabelName()
  hits = [i for i, inst in enumerate(body) if _isBranchTo(inst, target)]
  if len(hits) != 1:
    raise RuntimeError(f"expected one branch to {target} in the region, found {len(hits)}")
  return body[:hits[0] + 1]


def preloopTailSegment(body: list) -> list:
  """The preloop path that jumps to the tail: from its skip-GR label up to the branch out.

  It takes K < DepthU, skips the prefetch loads and so issues none of the A loads.
  """
  target = Label("SkipPreloopGR", "").getLabelName()
  starts = [i for i, inst in enumerate(body) if isinstance(inst, Label) and inst.getLabelName() == target]
  if len(starts) != 1:
    raise RuntimeError(f"expected one {target} label in the preloop, found {len(starts)}")
  return truncateAfterBranch(body[starts[0]:], "SkipToEnd")


def bodyPredecessors(unrollFactor: int, pgr: int, fused: bool = False) -> Dict[str, List[str]]:
  """The regions that can run right before each region.

  Mirrors emitMainAndExitLoops: the preloop falls into copy 0 of the main loop;
  copy c exits to the load-free stages (loadFreeStages) one after the other.  The
  preloop leaves the pipeline in the state of copy 0, so its skip to the stage
  that is the j-th behind an exit enters the copies with (c + j) % uf == 0 (the
  stage a copy c exit runs j-th is at unroll index (c + j) % uf).  A skip enters
  through the part of the preloop up to its branch (preloopSkipSegments).

  fused: the kernel is a PostLoopStoreInNll one, whose NGLL and NLL each come as a
  plain arm and a fused-store arm (fusedArmName) behind the same guard.  An arm
  has the predecessors of its plain twin, and what follows a stage can follow
  either of its arms, which allows the arm pairs the guard never mixes.  Both
  arms issue the same loads, so allowing them costs no exactness.
  """
  assert pgr in (1, 2, 3), "the vmcnt predecessor graph models PGR 1 to 3"
  stages = loadFreeStages(pgr)
  preds = {"PRELOOP": []}
  for segment in preloopSkipSegments(pgr):
    preds[segment] = []
  for c in range(unrollFactor):
    preds[f"MAINLOOP_C{c}"] = [f"MAINLOOP_C{(c - 1) % unrollFactor}"] + (["PRELOOP"] if c == 0 else [])
    previous = [f"MAINLOOP_C{c}"]
    for j, stage in enumerate(stages, start=1):
      entry = [preloopEntry(pgr, stage)] if (c + j) % unrollFactor == 0 else []
      arms = [f"{stage}_C{c}"]
      if fused and stage in _FUSED_ARM_SUFFIX:
        arms.append(fusedArmName(stage, c))
      for arm in arms:
        preds[arm] = previous + entry
      previous = arms
  return preds


def _loadWrites(inst) -> frozenset:
  """VGPRs a buffer load writes; a load to LDS writes none."""
  params = inst.getParams()
  indices = _vgprIndices(params[0] if params else None)
  if indices is None:
    raise RuntimeError(f"a buffer load writes a named vgpr, its index is unknown: {inst}")
  return frozenset(indices)


def _mfmaSourceA(inst, aRegisters: frozenset) -> frozenset:
  """The registers of the direct-to-VGPR operand an MFMA reads as A."""
  indices = _vgprIndices(getattr(inst, "a", None))
  if indices is None:
    raise RuntimeError(f"an MFMA reads a named vgpr as A, its index is unknown: {inst}")
  return frozenset(indices) & aRegisters


def _waitedRegisters(body: list, position: int, aRegisters: frozenset) -> frozenset:
  """The A registers of the MFMAs behind the wait at position, up to the next tagged wait."""
  regs = set()
  for inst in body[position + 1:]:
    if isDtvWait(inst):
      break
    if _isMfma(inst):
      regs |= _mfmaSourceA(inst, aRegisters)
  return frozenset(regs)


def _checkCovered(name: str, body: list, aRegisters: frozenset):
  """Every MFMA that reads A has a tagged wait ahead of it in the body."""
  waited = False
  for inst in body:
    waited = waited or isDtvWait(inst)
    if _isMfma(inst) and not waited and _mfmaSourceA(inst, aRegisters):
      raise RuntimeError(f"{name}: an MFMA reads A with no direct-to-vgpr wait ahead of it in the body")


def _isTailOnlyJoin(label, rest: list) -> bool:
  """Whether label is the preloop's skip-GR label with the branch to the tail behind it.

  The skip enters with K < DepthU and skips the prefetch loads, and the branch to
  the tail re-tests that, so nothing that joins here reaches the loop or the exits.
  """
  skipGR = Label("SkipPreloopGR", "").getLabelName()
  toTail = Label("SkipToEnd", "").getLabelName()
  return label.getLabelName() == skipGR and any(_isBranchTo(inst, toTail) for inst in rest)


def _isLoadFreeJoin(label, before: list) -> bool:
  """Whether label is only entered by branches that skip no buffer load.

  Every path through the stretch then issues the same loads, so the walk may
  count it straight through.  The short branch around a 32-bit conditional branch
  and the scalar-only address setups of a PostLoopStoreInNll kernel (its preloop
  guard, the fused store's batch address) are of this kind.
  """
  target = label.getLabelName()
  sources = [i for i, inst in enumerate(before) if _isBranchTo(inst, target)]
  return bool(sources) and not any(_isVmemLoad(inst) for inst in before[sources[0] + 1:])


def _checkStraightLine(name: str, body: list):
  # A label inside a walked stretch is a join point, so a branch may skip loads this module would count.
  for position, inst in enumerate(body):
    if not isinstance(inst, Label):
      continue
    if not _isTailOnlyJoin(inst, body[position + 1:]) and not _isLoadFreeJoin(inst, body[:position]):
      raise RuntimeError(f"{name}: a label inside the region, the load count past it is not exact")


def _fewestBehindProducers(bodies, predecessors, name, end, pending, fewest, passed, depth, wait):
  """Fewest loads behind the latest producer of every register in pending, walking back from body[end].

  Raises when a path leaves a register with no producer, which a wait counting
  it would otherwise silently ignore.
  """
  body = bodies[name]
  _checkStraightLine(name, body[:end])
  pending = set(pending)
  for inst in reversed(body[:end]):
    if not _isVmemLoad(inst):
      continue
    hit = pending & _loadWrites(inst)
    if hit:
      pending -= hit
      fewest = passed if fewest is None else min(fewest, passed)
    passed += 1
    if not pending:
      return fewest
  if depth == 0 or not predecessors[name]:
    raise RuntimeError(f"{wait}: no load writes v{sorted(pending)} on a path to it")
  return min(
      _fewestBehindProducers(bodies, predecessors, pred, len(bodies[pred]), pending, fewest, passed,
                             depth - 1, wait)
      for pred in predecessors[name])


def assignExactDtvWaits(bodies: Dict[str, list], predecessors: Dict[str, List[str]],
                        aRegisters: frozenset, resolved: Collection[str]) -> List[Tuple[str, int, int]]:
  """Give every tagged A wait the vmcnt that retires the loads of the registers behind it.

  bodies: region name -> its instructions in order (flattenBody).
  predecessors: region name -> the regions that can run right before it.
  aRegisters: the VGPRs of the A operand tiles; only an MFMA reading them is waited for.
  resolved: the regions whose waits are set; the others (the preloop segments)
  only take part in the walk back, since their waits are the preloop's own.

  Returns the (region, index, count) of every wait it set.  A tagged wait in a
  region that is not in bodies, one with no MFMA reading A behind it, and a
  register no load on some path writes are generation errors, as is an MFMA
  with no tagged wait ahead of it in its body.
  """
  assigned = []
  for name, body in bodies.items():
    if name not in resolved:
      continue
    _checkCovered(name, body, aRegisters)
    for position, inst in enumerate(body):
      if not isDtvWait(inst):
        continue
      where = f"{name}[{position}]"
      if name not in predecessors:
        raise RuntimeError(f"{where}: a direct-to-vgpr wait in a region with no predecessor graph")
      registers = _waitedRegisters(body, position, aRegisters)
      if not registers:
        raise RuntimeError(f"{where}: no MFMA reads A behind the direct-to-vgpr wait")
      fewest = _fewestBehindProducers(bodies, predecessors, name, position, registers, None, 0,
                                      len(predecessors), where)
      if fewest > MAX_VMCNT:
        # Clamping would silently shorten the prefetch distance the schedule was built for.
        raise UnschedulableKernelError(
            f"{where}: a direct-to-vgpr A wait must leave {fewest} loads in flight, "
            f"above the vmcnt limit of {MAX_VMCNT}")
      count = fewest
      inst.vlcnt = count
      inst.comment = f"Wait GR (direct-to-vgpr A): {count} loads may stay in flight"
      assigned.append((name, position, count))
  return assigned
