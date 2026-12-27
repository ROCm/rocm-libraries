# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The values each searched LoopModel parameter may take for one Solution.

A parameter the user left at -1 is FREE and ranges over every value its constraints allow; a
stated one is a single-value domain, so a user fork is never overridden.  The domains here are
the cheap, nest-only bounds -- `registerShapes` -- and the evaluator still judges
every candidate, so a value listed here may yet be refused.
"""

from dataclasses import dataclass
from typing import NamedTuple, Tuple

from ....LoopModel import geometry as _geometry
from .. import Order
from . import perf


ORDER_PARAMS = ("WmmaInnerOrder", "WmmaOuterOrder", "WmmaFactorM", "WmmaFactorN", "WmmaFactorK")
REGISTER_PARAMS = ("PrefetchLocalRead", "ClusterLocalRead", "VgprGroup", "VgprAlloc")
SIDE_REGISTER_PARAMS = tuple(p + side for side in "AB" for p in REGISTER_PARAMS)
SPLIT_PARAMS = ("TDMSplitA", "TDMSplitB")
SEARCHED_PARAMS = ORDER_PARAMS + SIDE_REGISTER_PARAMS + SPLIT_PARAMS

#: Upper bound on a free WMMA factor, so a large tile cannot make the space explode.
MAX_FACTOR = 16
#: `ValidParameters` accepts VgprGroup 1 to 8.
MAX_VG = 8


@dataclass(frozen=True, order=True)
class OrderChoice:
  inner: int
  outer: int
  factorM: int
  factorN: int
  factorK: int

  def apply(self, kernel):
    kernel["WmmaInnerOrder"] = self.inner
    kernel["WmmaOuterOrder"] = self.outer
    kernel["WmmaFactorM"] = self.factorM
    kernel["WmmaFactorN"] = self.factorN
    kernel["WmmaFactorK"] = self.factorK
    kernel.pop("LoopOrder", None)
    # `Order.calculate` returns the order and Solution writes it.
    from ....SolutionStructs.Solution import Solution
    Solution.assignLoopModelOrder(kernel, Order.calculate(kernel))

  def params(self):
    return dict(zip(ORDER_PARAMS, (self.inner, self.outer, self.factorM, self.factorN,
                                   self.factorK)))


@dataclass(frozen=True, order=True)
class SideChoice:
  plr: int
  clr: int
  vg: int
  va: int

  def choice(self):
    return {"PrefetchLocalRead": self.plr, "ClusterLocalRead": self.clr,
            "VgprGroup": self.vg, "VgprAlloc": self.va}


@dataclass(frozen=True, order=True)
class RegisterChoice:
  a: SideChoice
  b: SideChoice

  def choice(self):
    return {"A": self.a.choice(), "B": self.b.choice()}

  def params(self):
    out = {}
    for side, value in (("A", self.a), ("B", self.b)):
      for name, v in value.choice().items():
        out[name + side] = v
    return out


def freeParams(userState) -> Tuple[str, ...]:
  """The searched parameters the user left free (-1) in `userState`.  The `TDMSplit` shorthand
  states both splits, which Solution refuses beside any other nonzero split."""
  free = []
  for name in SEARCHED_PARAMS:
    if name in SPLIT_PARAMS and userState.get("TDMSplit"):
      continue
    value = userState.get(name, -1)
    if value is None or int(value) == -1:
      free.append(name)
  return tuple(free)


def _divisors(n, limit):
  n = max(1, int(n))
  return [d for d in range(1, min(n, limit) + 1) if n % d == 0]


def _domain(name, free, pinned, values):
  if name in free:
    return list(values)
  return [int(pinned[name])]


def orderChoices(kernel, free, pinned):
  """Every distinct loop order the free order parameters allow, in canonical order.

  Two parameter sets that lower to the same `LoopOrder` word and factors are one order; the
  first in canonical order represents it.
  """
  forced = Order.forcedFactors(kernel)
  tiles = kernel["MIWaveTile"]
  loopIters = max(1, int(kernel["LoopIters"]))
  domains = {
      "WmmaInnerOrder": _domain("WmmaInnerOrder", free, pinned, range(1, 7)),
      "WmmaOuterOrder": _domain("WmmaOuterOrder", free, pinned, range(0, 4)),
  }
  for role, extent in (("M", tiles[0]), ("N", tiles[1]), ("K", loopIters)):
    name = Order.FACTOR_PARAM[role]
    values = [forced[role]] if forced[role] > 1 else _divisors(extent, MAX_FACTOR)
    domains[name] = _domain(name, free, pinned, values)
  seen, out = set(), []
  for inner in domains["WmmaInnerOrder"]:
    for outer in domains["WmmaOuterOrder"]:
      for fM in domains["WmmaFactorM"]:
        for fN in domains["WmmaFactorN"]:
          for fK in domains["WmmaFactorK"]:
            choice = OrderChoice(inner, outer, fM, fN, fK)
            try:
              word = Order.loopOrder(inner, outer, {"M": fM, "N": fN, "K": fK})
            except ValueError:
              continue
            key = (word, fM, fN, fK)
            if key in seen:
              continue
            seen.add(key)
            out.append(choice)
  return out


def sideChoices(shape, side, free, pinned, maxTiles=None):
  """Register tuples one operand may take under one loop order (`RegisterShape`).

  `maxTiles` is the most tiles a ring may hold: the VGPR budget over the operand's fragment
  registers.  A ring past it cannot fit whatever the other operand takes, so a free VA stops
  there, and with it a CLR=0 ring's read-ahead; a stated VA is kept for Solution to judge.
  None bounds them by the nest alone.

  A free PrefetchLocalRead stops at the read-ahead the code generator realizes: the chunk an
  earlier trip loaded (`perf.stagedLead`).  It lowers a longer one to the same loop, which
  would only be searched, built and timed a second time, in a rotating ring one buffer longer
  for each step.  A stated one is kept as stated.

  A free ClusterLocalRead stays 0, and a free ring is always longer than its read-ahead.  The
  resident ring, one buffer per unit of the trip, is offered as the rotating ring of that
  length: the two lower to the same instructions.
  """
  vgs = _domain("VgprGroup" + side, free, pinned, _divisors(shape.unit, MAX_VG))
  # A free ClusterLocalRead is searched as 0 only.  A resident ring is the rotating ring with one
  # buffer per unit of the trip: stated either way it lowers to the same instructions, so the
  # free VgprAlloc below reaches it and 1 would only repeat it.
  clrs = _domain("ClusterLocalRead" + side, free, pinned, (0,))
  out = []
  for vg in vgs:
    if vg < 1 or shape.unit % vg:
      continue
    maxVa = None if maxTiles is None else maxTiles // (shape.unit // vg)
    cap = max(1, shape.capBase * vg)
    reach = min(cap, perf.stagedLead(pinned, shape, side, vg))
    plrs = _domain("PrefetchLocalRead" + side, free, pinned, range(0, reach + 1))
    for plr in plrs:
      if plr > cap:
        continue
      for clr in clrs:
        if clr == 1:
          if shape.residentTiles % shape.unit:
            continue
          resident = max(1, shape.residentTiles // shape.unit * vg)
          # One slot per unit of the trip, and as in a rotating ring one of them is in use.
          if "PrefetchLocalRead" + side in free and plr >= resident:
            continue
          fits = maxVa is None or resident <= maxVa
          vas = _domain("VgprAlloc" + side, free, pinned, (resident,) if fits else ())
        else:
          # A ring must hold its read-ahead plus the unit in use: PLR >= VA lowers to a
          # different loop than tier 0 scores, and GIR refuses some as WRONG SOURCE.  One
          # longer than the positions it walks (times the groups) only repeats slots.
          low = plr + 1
          high = max(low, max(shape.positions, plr + 1) * vg)
          if maxVa is not None:
            high = min(high, maxVa)
          lengths = list(range(low, high + 1))
          # A position may hold several units, so the ring with one buffer per unit of the trip
          # can be longer than the positions: it keeps every unit's registers from trip to trip,
          # which is what ClusterLocalRead 1 states.
          whole = 0 if shape.residentTiles % shape.unit else shape.residentTiles // shape.unit * vg
          if whole > high and (maxVa is None or whole <= maxVa):
            lengths.append(whole)
          vas = _domain("VgprAlloc" + side, free, pinned, lengths)
          if "PrefetchLocalRead" + side in free or "VgprAlloc" + side in free:
            vas = [va for va in vas if int(va) > plr]
        for va in vas:
          out.append(SideChoice(plr, clr, vg, int(va)))
  return out


#: The roles each data operand is read over.
_READ_AXES = {"A": frozenset(("M", "K")), "B": frozenset(("N", "K"))}


class RegisterShape(NamedTuple):
  """One operand's register facts under the kernel's loop order, before any value is chosen.

  Everything here follows from the nest alone; PLR, CLR, VG and VA are then bounded by it:
  VG divides ``unit``, PLR is at most ``capBase * VG``, a CLR=0 ring is sized against
  ``positions`` and a CLR=1 ring holds ``residentTiles // unit * VG`` buffers.
  """
  side: str           #: "A" or "B"
  unit: int           #: the prefetch unit in tiles, after the factor axes divide it
  splitUnit: int      #: how many units the undivided inner role holds
  capBase: int        #: the read-ahead cap at VG=1
  reloads: bool       #: an all-inner operand, which re-reads its whole set every trip
  positions: int      #: the ring positions a CLR=0 ring is sized against
  foldFloor: int      #: the smallest CLR=0 ring a read folded across the broadcast axis allows
  residentTiles: int  #: the tiles a CLR=1 operand keeps resident
  unitModes: tuple = ()   #: the (axis, extent) pairs the prefetch unit spans
  varying: tuple = ()     #: the (axis, extent) pairs the operand varies over, in loop order


def registerShapes(kernel):
  """``{side: RegisterShape}`` for A and B under the kernel's ``LoopOrder``.

  THE SAME WALK AS `quantities.solution_dials`, which resolves the dials Solution writes and
  keeps these facts to itself.  The search needs them before any value is chosen, to bound
  each parameter's domain, so they are restated here, term for term; a unit test derives the
  dials from these shapes on every order of the tuned kernel and holds them to
  `solution_dials`'s (`test_register_shapes_give_the_dials_solution_derives`).

  AN OPERAND THE NEST NEVER STEPS (one tile, one K iteration: MIWaveTile M=1 with LoopIters=1
  leaves A none) varies over no axis.  It holds one tile, read once a trip, so it has no outer
  role to reload and every product below is the empty one, 1.
  """
  shape = Order.axes(kernel)
  axes = shape["axes"]
  extents = dict(axes)
  walked = tuple(
      (name, extent)
      for name, extent in axes
      if extent > 1
      or extents.get(name[:-1] + "o" if name.endswith("i") else name, 1) > 1
  )
  # THE FACTOR AXES, not the storage ones: an extra axis structures the walk whether or not
  # TDMSplit put a region behind it, so the unit, the rotation and the caps follow it.
  factor_axes = shape.get("factor_axes") or shape["regions"]
  all_regions = set(factor_axes["A"]) | set(factor_axes["B"])
  global_outer = next(
      (name[:1] for name, _extent in walked if name not in all_regions),
      walked[0][0][:1] if walked else "",
  )
  read_instances = kernel.get("ReadInstances") or {}
  shapes = {}

  for side in ("A", "B"):
    roles = _READ_AXES[side]
    regions = set(factor_axes[side])
    varying = tuple((name, extent) for name, extent in walked if name[:1] in roles)
    role_modes = tuple(item for item in varying if item[0] not in regions) or varying
    outer_role = role_modes[0][0][:1] if role_modes else ""
    inner_role = role_modes[-1][0][:1] if role_modes else ""
    reloads = bool(outer_role) and outer_role != global_outer
    original_unit = tuple(item for item in varying if item[0][:1] == inner_role)
    unit_modes = tuple(item for item in original_unit if item[0] not in regions)
    unit = _geometry.product(extent for _name, extent in unit_modes)
    original_tiles = _geometry.product(extent for _name, extent in original_unit)
    split_unit = max(1, original_tiles // max(1, unit))

    # The prologue warms one trip, so the read-ahead is at most the units in it: every tile the
    # operand walks, factor axes included, over the unit (which those tiles are a product of).
    cap_base = max(1, _geometry.product(extent for _name, extent in varying) // max(1, unit))

    rotation = varying if reloads else tuple(
        item for item in varying if item[0][:1] != outer_role)
    summation = tuple(item for item in varying if item[0][:1] == "K")
    enumerator = tuple(item for item in varying if item[0][:1] == outer_role)
    unpacked = _geometry.product(
        extent for name, extent in unit_modes
        if name not in {mode for mode, _extent in rotation})
    level = next((name for name, _extent in walked if name not in all_regions), None)
    reduction_ring = tuple(
        item for item in rotation if item[0][:1] == "K"
    ) if level and level.startswith("K") and unpacked > 1 else ()
    ring = reduction_ring or (summation if reloads else enumerator)
    if not reloads and not reduction_ring:
      # The ring is sized against the varying modes the unit does not index: the enumerator
      # is the unit itself once the free axes are all degenerate.
      unit_names = {name for name, _extent in unit_modes}
      ring = tuple(item for item in ring if item[0] not in unit_names)
    rotation_regions = regions & {name for name, _extent in rotation}
    positions = max(
        1,
        _geometry.product(
            extent for name, extent in ring if name not in rotation_regions),
    )

    folded = int(read_instances.get(side, 1) or 1) > 1
    broadcast_role = "N" if side == "A" else "M"
    positions_by_name = {name: index for index, (name, _extent) in enumerate(walked)}
    ring_at = [positions_by_name[name] for name, _extent in ring]
    unit_at = [positions_by_name[name] for name, _extent in unit_modes]
    folded_across_broadcast = folded and ring_at and unit_at and any(
        min(ring_at) < index < max(unit_at)
        for index, (name, _extent) in enumerate(walked)
        if name[:1] == broadcast_role
    )

    shapes[side] = RegisterShape(
        side=side,
        unit=unit,
        splitUnit=split_unit,
        capBase=cap_base,
        reloads=reloads,
        positions=positions,
        foldFloor=positions if folded_across_broadcast else 1,
        residentTiles=_geometry.product(extent for _name, extent in varying),
        unitModes=tuple(unit_modes),
        varying=tuple(varying),
    )
  return shapes
