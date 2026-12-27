# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Search the free LoopModel parameters for the cheapest candidates, best first.

Tier 0 scores every (order, register) pair from the nest alone (`perf.NestWalk`,
`perf.sideCost`): VGPRs, whether each ring is long enough to be correct, and the ds_load
latency each unit leaves exposed.  The two operands' register choices are independent here, so
each order keeps only its best few joint choices under budget.  An MX kernel's scale rings are
the one count asked of θ (`_ScaleRings`), once per distinct ring.

Ties go to fewer units loaded per trip (each pays the latency), then fewer steady-body copies,
then the canonical order; a choice over `MAX_COPIES` copies is not ranked.
The caller's `accept` judges each candidate in that order -- `expand.expandFork` builds its
Solution and emits its kernel, whose GIR lowering is the correctness verdict -- and the search
stops once `topK` are accepted.
"""

import copy
import itertools
import time
from collections import Counter
from dataclasses import replace
from typing import NamedTuple, Optional

from ....LoopModel.quantities import ring_turns
from . import evaluate, hw, perf, resources, space
from .report import AutoResult, Ranked


#: Joint register choices each loop order keeps after tier 0.
PER_ORDER = 16
#: Candidates a search returns by default.
TOP_K = 16
#: Candidates taken from one order choice (inner and outer order with the WMMA factors).
PER_ORDER_CHOICE = 2
#: Candidates a fork's acceptance (`acceptInOrder`) judges past Solution, per candidate it
#: keeps: at most this many times N emits, the N kept included.
EMITS_PER_KEPT = 4
#: Steady-body copies a candidate may have.  Emit time grows with the body (a 15-copy body
#: takes minutes to emit), and no kernel with more than 7 copies benchmarked best.
MAX_COPIES = 8
#: The TDMSplitA/B values, of which a free one searches those `splitDomain` keeps.
SPLIT_VALUES = (0, 1, 2)
#: The stage of a candidate the kernel writer refuses for needing more SGPRs than the target
#: has.  No searched parameter but the split moves a kernel's SGPRs, so once one candidate of a
#: split pair is refused here, none of the pair's later ones is judged.
SGPR_STAGE = "sgpr"


def _validChoices(kernel, walk, side, free, pinned, costs, rho, mx, budget, perPosition=0.0,
                  maxCopies=None):
  """`[(SideCost, SideChoice)]` for every choice whose ring fits `budget` VGPRs and is long
  enough to be correct; `perPosition` as `perf.sideCost`'s.

  A choice taking more than `maxCopies` steady-body copies is not scored: a joint choice takes
  the lcm of its sides' copies, and θ's scale ring only adds turns, so none with it is kept."""
  from math import gcd
  options = []
  maxTiles = int(budget // perf.fragmentRegs(kernel, side))
  for choice in space.sideChoices(walk.shapes[side], side, free, pinned, maxTiles):
    if maxCopies is not None and not choice.clr:
      units = max(1, len(walk.uses(side, choice.vg)))
      if choice.va // gcd(choice.va, units) > maxCopies:
        continue
    cost = perf.sideCost(kernel, walk, side, choice, costs, rho, mx, perPosition)
    if cost is not None:
      options.append((cost, choice))
  return options


class _ScaleRings:
  """θ's MX scale ring for one loop order's side choices -- its VGPRs and the trips it takes to
  come back to its first slot -- asked once per `(side, VgprGroup, VgprAlloc, ClusterLocalRead)`:
  θ sizes it from those and the order alone, not from the side's PLR or the other side's choice,
  so a fixed ring-valid partner stands in for the other side."""

  #: Partners tried before a choice keeps tier 0's estimate.
  PARTNERS = 4

  def __init__(self, state, order, kernel, valid, costs, asmCaps):
    self.state, self.order, self.kernel = state, order, kernel
    self.costs, self.asmCaps = costs, asmCaps
    self.partners = {side: [choice for _cost, choice in valid[side][:self.PARTNERS]]
                     for side in ("A", "B")}
    self.known = {}

  def __call__(self, side, choice):
    """`(VGPRs, turns)` of `side`'s scale ring under `choice`, or None when θ could not size
    it."""
    key = (side, choice.vg, choice.va, choice.clr)
    if key not in self.known:
      self.known[key] = None
      for partner in self.partners["B" if side == "A" else "A"]:
        registers = (space.RegisterChoice(choice, partner) if side == "A"
                     else space.RegisterChoice(partner, choice))
        ev = evaluate.exact(self.state, self.order, registers, self.costs, self.asmCaps,
                            orderedKernel=self.kernel)
        if ev.gpr is not None:
          self.known[key] = (int(ev.gpr.operands.get("MXS" + side, 0)),
                             _ringTurns(ev.theta, ev.S, "MXS" + side))
          break
    return self.known[key]


def _sideOptions(kernel, walk, side, costs, trip, options, scale=None):
  if scale is not None:
    exact = []
    for cost, choice in options:
      ring = scale(side, choice)
      if ring is not None:
        regs, turns = ring
        cost = replace(cost, regs=cost.ring + regs, copies=_lcm(cost.copies, turns))
      exact.append((cost, choice))
    options = exact
  landing = perf.tdmLandingLatency(kernel, costs)
  trip = max(trip, perf.tdmTripBound(kernel, costs, landing))
  # A window's shortfall counts only beyond the least the copies rule charges any body.
  floor = max(0.0, costs.tdmLatency - trip)
  perPosition = trip / float(walk.wmmas)
  def short(cost):
    alone = perf.tdmWindowExposed(cost.windows, landing, perPosition)
    return alone if alone > floor else 0.0
  # A choice another matches or beats on every count is never needed; of equals, the first in
  # canonical order stays.  Copies are no count to beat: more of them can lift a body over the
  # reduced cluster-handshake cadence (`perf.clusterHandshakes`), so only equal copies compare.
  def counts(cost):
    return (cost.regs, cost.exposed, cost.units, short(cost))

  options.sort(key=lambda item: (counts(item[0]), item[0].copies, item[1]))
  front = []
  for cost, choice in options:
    mine = counts(cost)
    if any(other.copies == cost.copies and all(o <= m for o, m in zip(counts(other), mine))
           for other, _choice in front):
      continue
    front.append((cost, choice))
  return front


class Tier0(NamedTuple):
  """One tier-0 candidate, ranked by `rank`.  What copies cost or save is in the score
  (`perf.tdmExposed`, `perf.clusterHandshakes`); past that they only lengthen the body, so of
  otherwise equal candidates the fewer copies rank first.  The VGPRs are not ranked: past the
  budget they buy no speed (one wave a SIMD either way)."""
  score: float      #: cycles per trip
  overlap: float    #: the score without the trip bound; orders the trips the bound ties
  units: int        #: units both operands load per trip
  vgpr: int         #: VGPRs besides the accumulator and `resources.fixedVgpr` of the state
  copies: int       #: steady-body copies
  order: space.OrderChoice
  registers: space.RegisterChoice

  def rank(self):
    return (self.score, self.overlap, self.units, self.copies, self.order, self.registers)


def _lcm(a, b):
  from math import gcd
  return a * b // gcd(a, b)


def _ringTurns(theta, depths, name):
  """Trips before every register ring of operand `name` is back where it started: what
  `quantities.ring_trip_copies` counts over all operands, for this one alone."""
  operand = theta.op(name)
  turns = 1
  for group in operand.fragment.groups():
    turns = _lcm(turns, ring_turns(theta, operand, depths.register_buffers(operand.name, group)))
  return max(1, turns)


def _walks(state, free, rejected, examples):
  """One `(order, kernel, walk)` per distinct nest, in canonical order.

  Two spellings of one nest (a factor whose other part is 1) are one candidate.  A spelling
  with an extent-1 axis gives θ a degenerate unit, which it may widen into more registers
  than the walk counts, so a spelling without one represents the nest when it has one.
  """
  nests = {}
  for order in space.orderChoices(state, free, state):
    kernel, reason = evaluate.applyOrder(state, order)
    if kernel is None:
      rejected["order"] += 1
      examples.setdefault("order", reason)
      continue
    try:
      walk = perf.NestWalk(kernel, space.registerShapes(kernel))
    except (ValueError, RuntimeError) as error:
      rejected["order"] += 1
      examples.setdefault("order", str(error))
      continue
    nest = tuple((name[0], extent) for name, extent in walk.axes if extent > 1)
    if not nest:
      rejected["order"] += 1
      examples.setdefault("order", "the trip is one WMMA; the search currently picks only nests "
                          "with M or N (extent > 1) innermost")
      continue
    if nest[-1][0] == "K":
      # The search currently does not pick K as the innermost axis: the innermost axis with
      # extent > 1 has to be M or N.
      rejected["order"] += 1
      examples.setdefault("order", "K is the innermost axis; the search currently picks only "
                          "M or N (extent > 1) there")
      continue
    degenerate = any(extent == 1 for _name, extent in walk.axes)
    held = nests.get(nest)
    if held is None or (held[0] and not degenerate):
      nests[nest] = (degenerate, order, kernel, walk)
  return sorted(((order, kernel, walk) for _degenerate, order, kernel, walk in nests.values()),
                key=lambda item: item[0])


def _tier0(state, free, costs, budget, keep=PER_ORDER, asmCaps=None, maxCopies=MAX_COPIES):
  """Every order's best joint register choices, best first: `[(score, vgpr, order, regs)]`.

  With `asmCaps` an MX kernel's scale rings are θ's (`_ScaleRings`); without, tier 0's
  estimate.  No trip beats the chip's memory on a full grid (`perf.memoryTripBound`).
  A joint choice with more than `maxCopies` steady-body copies is dropped (None: no cap)."""
  pt = state["ProblemType"]
  mx = bool(pt.get("MXBlockA") or pt.get("MXBlockB"))
  rejected, examples, out = Counter(), {}, []
  for order, kernel, walk in _walks(state, free, rejected, examples):
    cWmma, cLds, rho, dsLoads = perf.orderCore(kernel, walk, costs)
    loads = perf.tensorLoads(kernel)
    tdm = loads * costs.tdmIssueCycles + costs.tdmBarrierCycles * max(0, loads - 1)
    landing = perf.tdmLandingLatency(kernel, costs)
    # The trip waits on the TDM's landing and barriers, or on the chip's memory when the
    # running workgroups' tiles reach them slower.
    bound = max(perf.tdmTripBound(kernel, costs, landing),
                perf.memoryTripBound(kernel, costs))
    # A trip the tensor loads bound stretches its positions, and its windows with them.
    perPosition = max(cWmma, cLds, bound) / float(walk.wmmas)
    slabs = perf.tailSlabs(kernel)
    valid = {side: _validChoices(kernel, walk, side, free, state, costs, rho, mx, budget,
                                 perPosition, maxCopies)
             for side in ("A", "B")}
    scale = (_ScaleRings(state, order, kernel, valid, costs, asmCaps)
             if mx and asmCaps is not None else None)
    sideA = _sideOptions(kernel, walk, "A", costs, max(cWmma, cLds), valid["A"], scale)
    sideB = _sideOptions(kernel, walk, "B", costs, max(cWmma, cLds), valid["B"], scale)
    joint, tooLong = [], 0
    for costA, choiceA in sideA:
      for costB, choiceB in sideB:
        # The tail loop's slabs reuse the A and B rings and reserve only what they outgrow; that
        # total grows with each side's registers, so the sorted B list can stop on it.  The
        # writer's padding (`resources.gprCount`) does not, so it only skips a pair.
        regs = costA.regs + costB.regs + max(0, slabs - costA.ring - costB.ring)
        if regs > budget:
          break
        scaleA, scaleB = costA.regs - costA.ring, costB.regs - costB.ring
        regs += (resources.bankPadB(kernel, costs, costA.ring) - scaleA - scaleB
                 + resources.mxScaleRegion(kernel, costs, {"MXSA": scaleA, "MXSB": scaleB}))
        if regs > budget:
          continue
        copies = _lcm(costA.copies, costB.copies)
        if maxCopies is not None and copies > maxCopies:
          tooLong += 1
          continue
        handshakes = perf.clusterHandshakes(kernel, costs, cWmma, dsLoads, copies,
                                            max(cWmma, cLds))
        overlap = (max(cWmma, cLds) + costA.exposed + costB.exposed + tdm
                   + perf.tdmExposed(cWmma, cLds, copies, costs, costA.windows + costB.windows,
                                     perPosition, landing, bound)
                   + handshakes * costs.clusterHandshakeCycles + costs.tripOverhead)
        # The TDM moves one trip's loads in `landing` and the trip waits its barriers on top;
        # however the trip overlaps them, it cannot run faster than `bound`.  The trips the
        # bound ties still rank on their overlap.
        joint.append(Tier0(max(overlap, bound), overlap, costA.units + costB.units, regs, copies,
                           order, space.RegisterChoice(choiceA, choiceB)))
    if not joint and tooLong:
      rejected["copies"] += 1
      examples.setdefault("copies", "every register choice under %s fitting %d VGPRs takes more"
                          " than %d steady-body copies" % (kernel["LoopOrder"], budget, maxCopies))
      continue
    if not joint:
      rejected["budget"] += 1
      examples.setdefault("budget", "no register choice under %s fits %d VGPRs"
                          % (kernel["LoopOrder"], budget))
      continue
    joint.sort(key=Tier0.rank)
    out.extend(joint[:keep])
  out.sort(key=Tier0.rank)
  return out, rejected, examples


def _scored(state, free, asmCaps, costs=None, tier0PerOrder=PER_ORDER, maxCopies=MAX_COPIES):
  """`(result, scored)`: tier 0 of `state` with nothing accepted yet.  `scored` is every
  candidate tier 0 keeps as `(order choice, Ranked)`, in tier 0's order; `result` carries
  tier 0's refusal counts."""
  costs = costs or hw.costsFor(state.get("ISA")) or hw.GFX1250
  accumulator = int(state["MIWaveTile"][0]) * int(state["MIWaveTile"][1]) * max(
      1, int(state["MatrixInstM"]) * int(state["MatrixInstN"]) // int(state["WavefrontSize"]))
  fixed = resources.fixedVgpr(state, costs)
  budget = costs.maxVgpr - fixed - accumulator
  candidates, rejected, examples = _tier0(state, free, costs, budget, tier0PerOrder, asmCaps,
                                          maxCopies)
  result = AutoResult(None, rejected=rejected, examples=examples)
  result.searched = len(candidates) + sum(rejected.values())
  scored = []
  for candidate in candidates:
    params = dict(candidate.order.params())
    params.update(candidate.registers.params())
    scored.append((candidate.order,
                   Ranked(params, candidate.score, candidate.vgpr + fixed + accumulator,
                          units=candidate.units, copies=candidate.copies,
                          overlap=candidate.overlap)))
  return result, scored


def _refusal(result, stage, item):
  result.rejected[stage] += 1
  params = " ".join("%s=%s" % kv for kv in sorted(item.params.items()))
  if stage == SGPR_STAGE:
    params += (": the kernel needs more SGPRs than the target has, and its split pair's later"
               " candidates were not judged")
  result.examples.setdefault(stage, params)


def search(state, free, asmCaps, costs=None, topK=TOP_K, perOrder=PER_ORDER_CHOICE, band=None,
           tier0PerOrder=PER_ORDER, accept=None, maxCopies=MAX_COPIES):
  """Rank the free LoopModel parameters of `state` (a resolved Solution state).

  `free` names the parameters the user left at -1; every other searched parameter keeps the
  value `state` already has.  Returns an `AutoResult`; its `ranked[0]` is the winner.

  `perOrder` caps the candidates one order choice gets accepted, `tier0PerOrder` the register
  choices it scores and `maxCopies` a candidate's steady-body copies (None: no cap).  With
  `band` set the search keeps every candidate whose tier-0 score is within that fraction of the
  best, rather than stopping at `topK`.

  `accept(params)` judges each candidate in ranking order: it returns the stage that refuses it,
  or None.  A refused candidate is counted under that stage and takes neither a place in the
  ranking nor one of its order choice's, so the next one is tried, until `topK` are accepted or
  no candidate is left.
  """
  started = time.time()
  result, scored = _scored(state, free, asmCaps, costs=costs, tier0PerOrder=tier0PerOrder,
                           maxCopies=maxCopies)

  ranked, perOrderCount = [], Counter()
  ceiling = scored[0][1].score * (1.0 + band) if band is not None and scored else None
  for order, item in scored:
    if ceiling is not None:
      if item.score > ceiling:
        break
    elif len(ranked) >= topK:
      break
    # The slots are spread over loop orders rather than spent on one order's register
    # variants; an order's first candidates are its best, so the winner is unaffected.
    if perOrder is not None and perOrderCount[order] >= perOrder:
      continue
    if accept is not None:
      stage = accept(item.params)
      if stage is not None:
        _refusal(result, stage, item)
        if stage == SGPR_STAGE:
          break
        continue
    perOrderCount[order] += 1
    ranked.append(item)

  result.ranked = ranked
  result.winner = ranked[0] if ranked else None
  result.seconds = time.time() - started
  return result


def splitDomain(pristine, name):
  """A free split's values: none, or the split of the operand's strided axis.  A split of its
  contiguous axis packs each region apart in LDS (`split_packs_lds`), and the TDM moves the
  operand's bytes again for it."""
  from ...TDMSplit import split_of, split_packs_lds
  side = name[-1]
  unrollMajor = not pristine["ProblemType"].get("TLU" + side, False)
  return tuple(value for value in SPLIT_VALUES
               if not split_packs_lds(split_of({name: value}, side)[1], unrollMajor))


def splitPairs(pristine, free):
  domains = [splitDomain(pristine, name) if name in free else (int(pristine.get(name, 0) or 0),)
             for name in space.SPLIT_PARAMS]
  return [dict(zip(space.SPLIT_PARAMS, pair)) for pair in itertools.product(*domains)]


def rankSplits(pristine, free, deriveProbe, asmCaps, topK=TOP_K, accept=None, perPair=True,
               **options):
  """Search every split pair `free` allows, from its own starting derivation; one ranking.

  A free TDMSplitA/B changes what Solution derives (the LDS layout, the factor it pins, two
  SGPRs), so each split pair gets its own starting derivation and its own tier 0.
  `deriveProbe(state)` derives a copy of `pristine` with the pair stated and returns the
  derived state, or None when Solution refuses it; a refused pair is counted under `split`.
  `accept` is `search`'s, given the candidate's params with its split pair.  `options` go to
  `search`.

  `perPair` says where `topK` and `accept` apply:

  - True: each pair is searched on its own until `topK` of ITS candidates are accepted, and
    the pairs' lists are merged.  With four pairs that accepts, and so builds and emits, up to
    four times `topK`.  The Expand CLI lists each pair's `topK` this way.
  - False: the pairs' tier 0 rankings are merged first and candidates are accepted in that one
    order until `topK` are, each order choice's cap counted within its pair.  The first `topK`
    are the ones the per-pair search's merged list starts with, since each pair's accepted
    candidates are a prefix of what it would accept; only `topK` are built and emitted.
    `mergedSplits` and `acceptInOrder` are its two halves.
  """
  if not perPair:
    merged = mergedSplits(pristine, free, deriveProbe, asmCaps, topK=topK, **options)
    drive(acceptInOrder(merged, batch=1), accept)
    return merged.result

  searched = set(free) - set(space.SPLIT_PARAMS)
  merged = AutoResult(None)
  probes = _probes(pristine, free, deriveProbe, merged)
  for split, probe in probes:
    splitAccept = None if accept is None else (
        lambda params, split=split: accept(dict(params, **split)))
    result = search(probe, searched, asmCaps, topK=topK, accept=splitAccept, **options)
    for item in result.ranked:
      item.params.update(split)
    merged.ranked.extend(result.ranked)
    merged.rejected.update(result.rejected)
    for stage, reason in result.examples.items():
      merged.examples.setdefault(stage, reason)
    merged.searched += result.searched
    merged.seconds += result.seconds
  # Stable: candidates tied on every count keep their tier-0 order, and pairs their order.
  merged.ranked.sort(key=Ranked.key)
  merged.winner = merged.ranked[0] if merged.ranked else None
  return merged


def _probes(pristine, free, deriveProbe, merged):
  pairs = splitPairs(pristine, free)
  merged.splitPairs = len(pairs)
  probes = []
  for split in pairs:
    probe = copy.deepcopy(pristine)
    probe.update(split)
    probe = deriveProbe(probe)
    if probe is None:
      merged.rejected["split"] += 1
      merged.examples.setdefault("split", "Solution refuses %s" % split)
      continue
    probes.append((split, probe))
  return probes


class Merged(NamedTuple):
  """The split pairs' tier 0 rankings merged, with no candidate accepted yet."""
  result: AutoResult   #: the search's result: refusal counts now, its ranking once accepted
  entries: list        #: `(key, pair index, position, order choice, Ranked)`, in tier 0's order
  topK: int
  perOrder: int        #: candidates one order choice of one pair may have accepted
  started: float
  emitCap: Optional[int] = None  #: candidates past Solution judged, kept ones included


def mergedSplits(pristine, free, deriveProbe, asmCaps, topK=TOP_K, **options):
  """`rankSplits(perPair=False)` up to its first accept: every split pair's tier 0, merged."""
  if options.get("band") is not None:
    raise ValueError("a score band is kept per split pair: rankSplits(perPair=True)")
  options.pop("band", None)
  perOrder = options.pop("perOrder", PER_ORDER_CHOICE)
  searched = set(free) - set(space.SPLIT_PARAMS)
  merged = AutoResult(None)
  probes = _probes(pristine, free, deriveProbe, merged)
  started = time.time()
  entries = []
  for index, (split, probe) in enumerate(probes):
    result, scored = _scored(probe, searched, asmCaps, **options)
    merged.rejected.update(result.rejected)
    for stage, reason in result.examples.items():
      merged.examples.setdefault(stage, reason)
    merged.searched += result.searched
    for position, (order, item) in enumerate(scored):
      item.params.update(split)
      entries.append((item.key(), index, position, order, item))
  # Tier 0's order across the pairs; candidates tied on every count keep their pair's order
  # and the pairs theirs, as the per-pair merge's stable sort leaves them.
  entries.sort(key=lambda entry: entry[:3])
  return Merged(merged, entries, topK, perOrder, started, EMITS_PER_KEPT * topK)


def _walk(merged, stages):
  """`(index, stage)` of each of `merged.entries` that accepting them one at a time in tier 0's
  order judges, `stages[index]` its stage: a string refuses it; None, absent (not judged
  yet) or any other value accepts it.  A split pair with a candidate refused at `SGPR_STAGE`
  has none of its later candidates judged, and no candidate is judged once `merged.emitCap`
  of them got past Solution ("build").  Towards that cap, a candidate skipped at `perOrder`
  only for candidates not judged yet counts as emitted too: their refusal would judge it."""
  counts, accepted, overflowed, emitted = Counter(), 0, set(), 0
  unknown, skipped = Counter(), Counter()
  for at, entry in enumerate(merged.entries):
    if accepted >= merged.topK:
      return
    if merged.emitCap is not None and emitted + sum(
        min(skipped[choice], unknown[choice]) for choice in skipped) >= merged.emitCap:
      return
    if entry[1] in overflowed:
      continue
    choice = (entry[1], entry[3])
    if merged.perOrder is not None and counts[choice] >= merged.perOrder:
      skipped[choice] += 1
      continue
    stage = stages.get(at)
    yield at, stage
    if stage != "build":
      emitted += 1
    if stage == SGPR_STAGE:
      overflowed.add(entry[1])
    if not isinstance(stage, str):
      counts[choice] += 1
      accepted += 1
      unknown[choice] += at not in stages


def unjudged(merged, stages):
  """The indices of `merged.entries` that `_walk` judges and `stages` has no stage for.  Each
  is judged one at a time too, whatever their stages turn out: a refusal only walks further."""
  return [at for at, _stage in _walk(merged, stages) if at not in stages]


def acceptInOrder(merged, batch=None, judged=None):
  """Accept `merged`'s candidates in tier 0's order until `topK` are, into `merged.result`.

  A generator: it yields the params of the next candidates to judge and is sent their
  stages (`search`'s `accept` verdicts, None for accepted), until none is left to judge.
  `judged` maps entries' indices to stages already known.  Each batch is the first `batch`
  (None: all) of the `unjudged` candidates, those the one-at-a-time acceptance judges if
  every candidate not judged yet is accepted; a refusal adds the next ones.  Every candidate
  yielded is one the one-at-a-time acceptance judges, so the ranking and the refusals are
  its own for any `batch`, and only refusals take another batch.
  """
  result, entries = merged.result, merged.entries
  stages = dict(judged or {})
  while True:
    todo = unjudged(merged, stages)
    if not todo:
      break
    todo = todo if batch is None else todo[:batch]
    got = yield [entries[at][4].params for at in todo]
    stages.update(zip(todo, got))
  emitted = 0
  for at, stage in _walk(merged, stages):
    emitted += stage != "build"
    if stage is None:
      result.ranked.append(entries[at][4])
    else:
      _refusal(result, stage, entries[at][4])
  if merged.emitCap is not None and emitted >= merged.emitCap and len(result.ranked) < merged.topK:
    result.emitCap = merged.emitCap
  result.seconds = time.time() - merged.started
  result.winner = result.ranked[0] if result.ranked else None


def drive(acceptance, accept):
  """Run an `acceptInOrder`-style generator to its end, judging each batch with `accept`
  (None accepts every candidate)."""
  try:
    batch = next(acceptance)
    while True:
      batch = acceptance.send([None if accept is None else accept(params) for params in batch])
  except StopIteration:
    pass
