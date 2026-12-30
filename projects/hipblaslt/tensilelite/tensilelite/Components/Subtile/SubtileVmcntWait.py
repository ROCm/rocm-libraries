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
are counted.  Stores share the vmcnt counter, so a store issued behind the
producer makes the wait conservative: it waits for more than needed, which is safe
and only costs latency in the fused NLL arm, where PostLoopStoreInNll stores sit
between loads.  Stores are not counted because load/store retirement order is not
guaranteed, and counting an op that is not issued would be a race.

A label that a branch enters after skipping a load is a join of paths that issue
different numbers of loads.  The walk back forks there, one path per way in, and
the fewest count wins.  For the run-time bias type of the epilogue hoist this
includes the impossible "no type matched" path, so a wait can leave one load less
in flight than the real paths would allow: safe, and free since those loads have
retired by then.  The retire checks run on each such path (loadSkippingRuns).
"""

import re
from dataclasses import dataclass
from typing import Collection, Dict, List, Optional, Tuple

from rocisa.code import Label
from rocisa.instruction import SBranch, SEndpgm
from .InstructionPredicates import _bodyLeaves, _isBranch, _isComment, _isMfma, _isVmemLoad, _isWaitCnt, vgprIndicesOrNone
from .LogicalScheduler import (
    PGR3_NO_MT1_LABEL, PGR3_ONLY_MT1_LABEL, PGR3_WAIT_DONE_LABEL, UnschedulableKernelError)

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
  assert pgr in (1, 2, 3), "subtile waits require pgr 1, 2 or 3"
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


def _branchTarget(inst) -> Optional[str]:
  """The label name inst branches to, or None when it is no branch."""
  if _isLongBranch(inst):
    return inst.longBranchLabel
  if _isBranch(inst):
    return getattr(inst, "labelName", None)
  return None


def _isBranchTo(inst, target: str) -> bool:
  return _branchTarget(inst) == target


def collectBranchTargets(instructions) -> frozenset:
  """The names of every label an instruction of instructions branches to."""
  return frozenset(target for inst in instructions if (target := _branchTarget(inst)) is not None)


def _endsRun(inst) -> bool:
  """Whether nothing falls through inst.

  The s_setpc of a 32-bit branch is left out on purpose: its guard is a separate
  short branch, so treating it as conditional only over-approximates the paths.
  """
  return isinstance(inst, (SBranch, SEndpgm))


def _fallsInto(body: list, position: int) -> bool:
  """Whether the instruction before body[position] can run into it."""
  for inst in reversed(body[:position]):
    if _isComment(inst):
      continue
    # Another label's own entries decide for the stretch behind it.
    return isinstance(inst, Label) or not _endsRun(inst)
  return True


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


def preloopWaitRuns(body: list) -> Dict[str, list]:
  """The ways through a PGR3 preloop with guarded wait paths, by the stage each one enters.

  The NLL and NGLL routes jump over the stages they do not consume and meet the
  wait paths at their own wait, so what they leave in flight is only what they
  issued.  The route into the loop and the first NGLL body issues every stage.
  Following each route's branches leaves out the code it skips, which a walk
  back would otherwise count as issued.  The landing labels are left out too,
  as nothing else enters a route.  Empty when the preloop has no such guards.
  """
  names = {name: Label(name, "").getLabelName()
           for name in (PGR3_NO_MT1_LABEL, PGR3_ONLY_MT1_LABEL, PGR3_WAIT_DONE_LABEL)}
  labels = {inst.getLabelName(): i for i, inst in enumerate(body) if isinstance(inst, Label)}
  if names[PGR3_ONLY_MT1_LABEL] not in labels:
    return {}
  followed = {"NLL": (PGR3_NO_MT1_LABEL, PGR3_WAIT_DONE_LABEL),
              "NGLL": (PGR3_ONLY_MT1_LABEL, PGR3_WAIT_DONE_LABEL),
              "NGLLFirst": (PGR3_WAIT_DONE_LABEL,)}
  runs = {}
  for stage, guards in followed.items():
    targets = {names[guard] for guard in guards}
    run, position = [], 0
    while position < len(body):
      inst = body[position]
      run.append(inst)
      target = _branchTarget(inst)
      jump = labels[target] if target in targets else position + 1
      assert jump > position, f"{target} must be a forward branch"
      position = jump
    runs[stage] = [inst for inst in run if not (isinstance(inst, Label) and inst.getLabelName() in targets)]
  return runs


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
  indices = vgprIndicesOrNone(params[0] if params else None)
  if indices is None:
    raise RuntimeError(f"a buffer load writes a named vgpr, its index is unknown: {inst}")
  return frozenset(indices)


def _mfmaSourceA(inst, aRegisters: frozenset) -> frozenset:
  """The registers of the direct-to-VGPR operand an MFMA reads as A."""
  indices = vgprIndicesOrNone(getattr(inst, "a", None))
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
  """Whether label is one of the preloop's skip labels with the branch to the tail behind it.

  The skips enter with K < DepthU and skip prefetch loads (the A and B loads to the
  scale-setup label, the scale loads to the skip-GR label), and the branch to the
  tail re-tests that, so nothing that joins here reaches the loop or the exits.
  """
  skips = {Label(name, "").getLabelName() for name in ("SkipPreloopGR", "PreloopScaleSetup")}
  toTail = Label("SkipToEnd", "").getLabelName()
  return label.getLabelName() in skips and any(_isBranchTo(inst, toTail) for inst in rest)


def _isLoadFreeJoin(sources: List[int], before: list) -> bool:
  """Whether a label is only entered by branches that skip no buffer load.

  Every path through the stretch then issues the same loads, so the walk may
  count it straight through.  The short branch around a 32-bit conditional branch
  and the scalar-only address setups of a PostLoopStoreInNll kernel (its preloop
  guard, the fused store's batch address) are of this kind.
  """
  return not any(_isVmemLoad(inst) for inst in before[sources[0] + 1:])


@dataclass(frozen=True)
class _Join:
  """The ways into a label whose paths issue different numbers of loads."""
  sources: Tuple[int, ...]  # Indices of the forward branches that enter the label.
  fallsThrough: bool


class _Joins:
  """The joins of the labels of the bodies, found on demand.

  branchTargets names every branch target of the kernel, so that a label some
  branch outside the bodies enters is refused: the walk cannot tell its paths.
  """

  def __init__(self, bodies: Dict[str, list], branchTargets: Collection[str]):
    self._bodies = bodies
    self._branchTargets = branchTargets
    self._cache = {}

  def at(self, name: str, position: int) -> Optional[_Join]:
    """The join of the label at bodies[name][position], None when the walk may go straight through it."""
    key = (name, position)
    if key not in self._cache:
      self._cache[key] = self._find(name, position)
    return self._cache[key]

  def _find(self, name: str, position: int) -> Optional[_Join]:
    body = self._bodies[name]
    label = body[position]
    if _isTailOnlyJoin(label, body[position + 1:]):
      return None
    target = label.getLabelName()
    sources = [i for i, inst in enumerate(body) if _isBranchTo(inst, target)]
    if any(source > position for source in sources):
      raise RuntimeError(
          f"{name}: label {target} is entered by a backward branch, the load count past it is not exact")
    if not sources:
      # Skipped when the label has in-region sources: label names repeat across regions, so a label cannot be both skipped to in-region and entered from outside.
      if target in self._branchTargets or any(
          other != name and any(_isBranchTo(inst, target) for inst in instructions)
          for other, instructions in self._bodies.items()):
        raise RuntimeError(
            f"{name}: label {target} is entered from outside the region, the load count past it is not exact")
      # Only reached by falling through, like the first type label of the hoisted bias loads.
      return None
    if _isLoadFreeJoin(sources, body[:position]):
      return None
    return _Join(tuple(sources), _fallsInto(body, position))


def _fewestBehindProducers(bodies, joins, predecessors, name, end, pending, fewest, passed, depth, wait):
  """Fewest loads behind the latest producer of every register in pending, walking back from body[end].

  A label that is a join forks the walk into one per way in, and the least count wins.
  Raises when a path leaves a register with no producer, which a wait counting
  it would otherwise silently ignore.
  """
  body = bodies[name]
  pending = set(pending)
  for position in range(end - 1, -1, -1):
    inst = body[position]
    if isinstance(inst, Label):
      join = joins.at(name, position)
      if join is None:
        continue
      ways = list(join.sources) + ([position] if join.fallsThrough else [])
      return min(_fewestBehindProducers(bodies, joins, predecessors, name, way, pending, fewest, passed, depth, wait)
                 for way in ways)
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
      _fewestBehindProducers(bodies, joins, predecessors, pred, len(bodies[pred]), pending, fewest, passed,
                             depth - 1, wait)
      for pred in predecessors[name])


def loadSkippingRuns(body: list) -> List[list]:
  """Every instruction sequence a wave can run through body, one per way past the branches that skip a load.

  Only a forward branch to a label of body that skips a buffer load forks the
  run (the tail-only join is left out: its entry cannot reach the code behind
  it); every other branch is taken as not taken, which is how a linear walk
  reads the body.  An unconditional branch has no not-taken run.
  """
  labels = {inst.getLabelName(): i for i, inst in enumerate(body) if isinstance(inst, Label)}

  def skipsLoad(branch: int) -> bool:
    target = _branchTarget(body[branch])
    jump = labels.get(target) if target is not None else None
    if jump is None or jump <= branch or _isLongBranch(body[branch]):
      return False
    if _isTailOnlyJoin(body[jump], body[jump + 1:]):
      return False
    return any(_isVmemLoad(inst) for inst in body[branch + 1:jump])

  def runsFrom(start: int) -> List[list]:
    for i in range(start, len(body)):
      if not skipsLoad(i):
        continue
      head = body[start:i + 1]
      runs = [head + run for run in runsFrom(labels[_branchTarget(body[i])])]
      if not _endsRun(body[i]):
        runs += [head + run for run in runsFrom(i + 1)]
      return runs
    return [body[start:]]

  return runsFrom(0)


def assignExactDtvWaits(bodies: Dict[str, list], predecessors: Dict[str, List[str]],
                        aRegisters: frozenset, resolved: Collection[str],
                        branchTargets: Collection[str] = ()) -> List[Tuple[str, int, int]]:
  """Give every tagged A wait the vmcnt that retires the loads of the registers behind it.

  bodies: region name -> its instructions in order (flattenBody).
  predecessors: region name -> the regions that can run right before it.
  aRegisters: the VGPRs of the A operand tiles; only an MFMA reading them is waited for.
  resolved: the regions whose waits are set; the others (the preloop segments)
  only take part in the walk back, since their waits are the preloop's own.
  branchTargets: every branch target of the kernel, to refuse a label entered from outside the bodies.

  Returns the (region, index, count) of every wait it set.  A tagged wait in a
  region that is not in bodies, one with no MFMA reading A behind it, and a
  register no load on some path writes are generation errors, as is an MFMA
  with no tagged wait ahead of it in its body.
  """
  assigned = []
  joins = _Joins(bodies, branchTargets)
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
      fewest = _fewestBehindProducers(bodies, joins, predecessors, name, position, registers, None, 0,
                                      len(predecessors), where)
      if fewest > MAX_VMCNT:
        # Clamping would silently shorten the prefetch distance the schedule was built for.
        raise UnschedulableKernelError(
            f"{where}: a direct-to-vgpr A wait must leave {fewest} loads in flight, "
            f"above the vmcnt limit of {MAX_VMCNT}")
      inst.vlcnt = fewest
      inst.comment = f"Wait GR (direct-to-vgpr A): {fewest} loads may stay in flight"
      assigned.append((name, position, fewest))
  return assigned
