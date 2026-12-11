# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What a LoopModel candidate costs per main-loop trip, in cycles of one wave, from the nest
alone (tier 0, before θ is built).

Tier 0 charges each tensor_load_to_lds its issue (`tdmIssueCycles`, `tensorLoads` per trip) and
at least the latency the legal window leaves (`NestWalk.tdmWindow`), which a schedule can only
shorten.  The s_wait_tensorcnt depth StinkyTofu emits is set on the scheduled loop, so tier 0
does not see it.
"""

import sys
from bisect import bisect_left
from dataclasses import dataclass
from math import ceil, isfinite


def _mx(kernel):
  pt = kernel["ProblemType"]
  return bool(pt.get("MXBlockA") or pt.get("MXBlockB"))


def wmmaCycles(kernel, costs):
  mi = kernel["MatrixInstruction"]
  return costs.wmma(mi[0], mi[1], mi[2], _mx(kernel))


def tensorLoads(kernel):
  """tensor_load_to_lds instructions per trip: one per storage region of each descriptor set
  (a fused set -- A with its MX scales -- is one walk)."""
  from ...TDMFuse import tdmFusedGroups
  from ...TDMSplit import set_regions
  # An MX scale rides the TDM when its operand does (`KernelWriterAssembly.tdmDescriptorOwners`).
  mx = kernel.get("ProblemType") or {}
  operands = [tc for tc in ("A", "B", "MXSA", "MXSB")
              if kernel.get("enableTDM" + tc.removeprefix("MXS"))
              and (not tc.startswith("MXS") or mx.get("MXBlock" + tc[-1]))]
  sets, seen = [], set()
  for tc in operands:
    if tc in seen:
      continue
    members = next((g for g in tdmFusedGroups(kernel) if tc in g), (tc,))
    seen.update(members)
    sets.append(set_regions(kernel, tc))
  return sum(sets)


def tdmExposed(cWmma, cLds, copies, costs, windows=(), perPosition=0.0, landing=None, bound=0.0):
  """tensor_load_to_lds latency a trip leaves exposed: the larger of what its steady-body copies
  and its operands' legal windows (`tdmWindowExposed`) leave.  `perPosition` is the trip's
  cycles per WMMA position, `max(cWmma, cLds, bound) / wmmas`: an LDS-bound trip spreads
  them out, and so does one the tensor loads bound.
  The windows are timed with the hardware `landing` latency (`tdmLandingLatency`), the copies
  with the calibrated `tdmLatency`.

  The wait depth is set after scheduling (StinkyWaitCntInsertionPass): a one-copy body waits
  for s_wait_tensorcnt 0 every trip, a fraction of a trip after the load it retires issued, so
  nearly all the latency shows; a longer body keeps each load in flight about one trip, and
  that trip is no shorter than `bound` (`tdmTripBound`).
  """
  copied = max(0.0, costs.tdmLatency - (max(cWmma, cLds, bound) if copies > 1 else 0.0))
  landing = costs.tdmLatency if landing is None else landing
  return max(copied, tdmWindowExposed(windows, landing, perPosition))


def tdmWindowExposed(windows, latency, perPosition):
  """Cycles per trip the WMMAs wait on tensor loads issued and retired at the edges of their
  legal windows (`NestWalk.tdmWindow`), however the schedule places them.

  `windows` holds one `(free, need, ret)` per TDM operand, or `(free, need, ret, share)` per
  storage region of a split one (`SideCost.windows`): each load issues `ret` cycles after the
  read at `free`, once that read has returned, and lands `share` of `latency` later.  One
  in-order clock: a wait delays every later WMMA, and a load issued before it keeps landing
  through it.
  """
  waits, total = [], 0.0
  for free, need, ret, *share in sorted((w for w in windows if w is not None), key=lambda w: w[1]):
    landing = latency * (share[0] if share else 1.0)
    before = sum(wait for at, wait in waits if at <= free)
    wait = max(0.0, free * perPosition + ret + before + landing
               - (need * perPosition + total))
    waits.append((need, wait))
    total += wait
  return total


def drainLatency(costs, latency, loads, waves, bytesPerLane=16):
  """StinkyTofu `computeDynamicDrainLatency`: one burst of `loads` ds_loads `bytesPerLane` wide,
  `waves` resident sharing the return queue."""
  low, high = costs.dsDrainWaves
  waves = min(high, max(low, int(waves)))
  depth = costs.dsQueueDepth
  if depth <= 0 or loads <= 1:
    drain = latency
  elif loads <= depth:
    drain = latency + (loads - 1) * waves
  else:
    drain = latency + (depth - 1) * waves \
        + (loads - depth) * waves // costs.dsLoadThroughput(bytesPerLane)
  return min(drain, costs.dsLoadMaxDrain(bytesPerLane))


def tdmTransfer(kernel):
  """`(rows, bytes, splitBytes)` a trip's tensor loads move.

  A row is one contiguous run of global memory: an operand walks its free extent of rows when
  the reduction axis is contiguous (TLU 0) and DepthU rows when the free axis is (TLU 1).
  `rows` and `bytes` are the unsplit transfer.  A split that cuts the contiguous axis
  (`split_packs_lds`) loads each region's half-rows separately, and on gfx1250 that costs about
  another pass over the operand's bytes, whatever the half-row's length: `splitBytes` is that
  operand's bytes once per extra region.  Whether the half-row cuts a 256-byte cache line does not
  matter: it adds one L2 request per row, all hits, and no time.  The MX scales, about 3% of an
  MXF8 trip, are left out."""
  from ...TDMSplit import split_of, split_packs_lds
  pt = kernel["ProblemType"]
  depthU = int(kernel.get("DepthU", 0) or 0)
  rows = payload = splitBytes = 0.0
  for tc, index in (("A", "0"), ("B", "1")):
    if not kernel.get("enableTDM" + tc):
      continue
    tile = int(kernel.get("MacroTile" + index, 0) or 0)
    tlu = bool(pt.get("TLU" + tc))
    factor, axis = split_of(kernel, tc)
    dataType = pt.get("DataType" + tc) or pt["DataType"]
    rows += depthU if tlu else tile
    operand = tile * depthU * dataType.numBytes()
    payload += operand
    if split_packs_lds(axis, not tlu):
      splitBytes += operand * (factor - 1)
  return rows, payload, splitBytes


def tdmLandingLatency(kernel, costs):
  """Hardware cycles from a trip's tensor loads issuing to the last landing: `tdmRowCycles`
  per row they walk, or `tdmBytesPerCycle` for the bytes when that is longer, plus the bytes a
  split that cuts the contiguous axis moves again at `tdmSplitBytesPerCycle` (`tdmTransfer`)."""
  rows, payload, splitBytes = tdmTransfer(kernel)
  return (max(costs.tdmRowCycles * rows, payload / float(costs.tdmBytesPerCycle))
          + splitBytes / float(costs.tdmSplitBytesPerCycle))


def tdmTripBound(kernel, costs, landing=None):
  """The shortest trip the tensor loads allow: their landing, the barrier chain every trip waits
  through (`tdmTripSync`), and the barriers each tensor load per wave beyond the first brings
  (`tdmBarrierCycles`).  On gfx1250 a TDM-bound trip runs at it, not at the landing alone:
  unsplit F8 TN trips run 1340-1370 cycles against a 1092 landing, and splitting the strided
  axis, which moves nothing more, still adds 60-210 a trip."""
  landing = tdmLandingLatency(kernel, costs) if landing is None else landing
  return landing + costs.tdmTripSync + costs.tdmBarrierCycles * max(0, tensorLoads(kernel) - 1)


# --- tier 0: the nest walk, priced before θ is built --------------------------------------------

#: `sum()` of floats is Neumaier-compensated from Python 3.12, plain left to right before it.
_COMPENSATED_SUM = sys.version_info >= (3, 12)


def _neumaier(running, compensation, x):
  """One step of `sum()`'s compensated float sum: `(running, compensation)` after adding `x`."""
  t = running + x
  if abs(running) >= abs(x):
    compensation += (running - t) + x
  else:
    compensation += (x - t) + running
  return t, compensation


class NestWalk:
  """Where one loop order first uses each prefetch unit, from the nest alone.

  The walk is the WMMA sequence of one trip -- every point of the ordered axes, outermost first.
  An operand's unit is one value of its axes outside the unit, plus which of the VG sub-units
  of the unit axes the point falls in; a ds_load must land before the FIRST WMMA that uses it,
  and PLR moves its issue that many first-uses earlier.  Revisiting a unit costs no load: θ
  counts one load per presence tile (`presence_tiles`), which every lowered candidate
  confirms.
  """

  def __init__(self, kernel, shapes):
    from .. import Order
    ordered = Order.axes(kernel)
    axes = [(name, int(extent)) for name, extent in ordered["axes"]]
    self.axes = axes
    self.wmmas = 1
    for _name, extent in axes:
      self.wmmas *= max(1, extent)
    self.shapes = shapes
    #: The axes each side's TDMSplit stores in separate regions, each region its own tensor load.
    self.regionAxes = {side: tuple(ordered["regions"].get(side, ())) for side in ("A", "B")}
    self._firstUses = {}
    self._regions = {}
    self._streams = {}

  def uses(self, side, vg):
    """`[(first, last)]` WMMA positions of each of `side`'s units (VG sub-units), by first use."""
    key = (side, vg)
    if key in self._firstUses:
      return self._firstUses[key]
    shape = self.shapes[side]
    roles = {"A": ("M", "K"), "B": ("N", "K")}[side]
    unitNames = [name for name, _extent in shape.unitModes]
    unitExtents = dict(shape.unitModes)
    perSub = max(1, shape.unit // max(1, vg))
    names = [name for name, _extent in self.axes]
    extents = [extent for _name, extent in self.axes]
    regionAt = [(names.index(name), extents[names.index(name)])
                for name in self.regionAxes[side] if name in names]
    seen, uses, regions = {}, [], []
    coord = [0] * len(names)
    for position in range(self.wmmas):
      rest = position
      for index in range(len(names) - 1, -1, -1):
        coord[index] = rest % max(1, extents[index])
        rest //= max(1, extents[index])
      flat, stride = 0, 1
      for name in reversed(unitNames):
        flat += coord[names.index(name)] * stride
        stride *= unitExtents[name]
      unitKey = tuple(coord[i] for i, name in enumerate(names)
                      if name[:1] in roles and name not in unitExtents) + (flat // perSub,)
      if unitKey not in seen:
        seen[unitKey] = len(uses)
        uses.append([position, position])
        region = 0
        for index, extent in regionAt:
          region = region * extent + coord[index]
        regions.append(region)
      else:
        uses[seen[unitKey]][1] = position
    uses = [tuple(use) for use in uses]
    self._firstUses[key] = uses
    self._regions[key] = regions
    return uses

  def unitRegions(self, side, vg):
    """The storage region of each of `side`'s units, in `uses` order; all 0 when unsplit."""
    self.uses(side, vg)
    return self._regions[(side, vg)]

  def distances(self, side, vg, steps, buffers=None):
    """WMMAs between each unit's load issue and its first use, or None when the ring is too
    small to be correct.

    A unit's load issues `steps` first-uses early, but no earlier than the last use of the unit
    that held its buffer before it: a CLR=0 ring of `buffers` slots hands them out in first-use
    order, and a unit the walk comes back to (an A unit across N) keeps its slot until then.
    A slot not free by the unit's own first use is the plan's WRONG SOURCE.  A resident (CLR=1)
    operand is a ring of one slot per unit of the trip, reloaded every trip; `buffers=None` puts
    no slot limit on the loads.
    """
    trip = self._trip(side, vg, steps, buffers)
    if trip is None:
      return None
    return [first - issued for issued, first in trip]

  def exposure(self, side, vg, steps, buffers, latency, perWmma):
    """Cycles per trip the matrix queue waits on `side`'s ds_loads, or None like `distances`.

    One in-order clock over three trips laid end to end, keeping the third: a unit's wait
    delays every later WMMA, and a load issued before that wait keeps draining through it, so a
    burst of refills that are all short of `latency` pays about one latency, not one each.
    """
    stream = self._stream(side, vg, steps, buffers)
    if stream is None:
      return None
    n = len(stream) // 3
    # A unit's first use is later than every earlier unit's (`uses` is in first-use order, and
    # each trip is shifted past the last), so the earlier units that waited before this one's
    # issue are a prefix of them: the first `bisect(firsts, issued)`, and no more than the
    # units before it.  `before` is that prefix's `sum()` and `total` the plain running sum.
    firsts = [first for _issued, first in stream]
    prefix = [0]
    waits = []
    total = 0.0
    running, compensation = 0.0, 0.0
    for g, (issued, first) in enumerate(stream):
      before = prefix[min(g, bisect_left(firsts, issued))]
      wait = max(0.0, issued * perWmma + before + latency - (first * perWmma + total))
      waits.append(wait)
      total += wait
      if _COMPENSATED_SUM:
        running, compensation = _neumaier(running, compensation, wait)
        prefix.append(running + compensation if compensation and isfinite(compensation)
                      else running)
      else:
        prefix.append(total)
    return sum(waits[2 * n:])

  def tdmWindow(self, side, vg, steps, buffers, depth):
    """`(free, need)`: WMMA positions, from the start of the trip that uses K chunk c, of the
    last ds_load of the chunk whose LDS buffer c's tensor_load overwrites, and of the first
    ds_load of c; None when the ring is too small to be correct (`distances`).

    In a ring of `depth` buffers chunk c overwrites chunk c-depth: its load can issue once
    those reads have returned (write-after-read) and must land by c's first read
    (read-after-write).      PLR moves both ends alike.  Which trip the loop issues the load in
    (`PrefetchGlobalRead`) is the schedule's choice, so it does not bound the window.
    """
    windows = self.tdmWindows(side, vg, steps, buffers, depth)
    if not windows:
      return None
    return max(free for free, _need in windows), min(need for _free, need in windows)

  def tdmWindows(self, side, vg, steps, buffers, depth):
    """`tdmWindow` of each storage region's tensor load, in region order, or None like it.

    A split side loads each region with its own tensor_load, and each is guarded by its own
    region's reads: region r of chunk c overwrites region r of chunk c-depth only.  So a region's
    load may issue once that region's last read has returned, and must land by the first read of
    that region, which can be well after the side's first read.  Unsplit, the one region is the
    whole side and this is `tdmWindow`.
    """
    depth = max(1, int(depth))
    trip = self._trip(side, vg, steps, buffers)
    if not trip:
      return None
    regions = self.unitRegions(side, vg)
    # Chunk c's loads issue in its own trip, chunk c-depth's `depth` trips before (`_trip`).
    back = depth * self.wmmas
    windows = []
    for region in sorted(set(regions)):
      issued = [trip[i][0] for i in range(len(regions)) if regions[i] == region]
      windows.append((max(issued) - back, min(issued)))
    return windows

  def _trip(self, side, vg, steps, buffers):
    """`[(issued, first)]` WMMA positions of the units of one trip, or None when a unit's ring
    slot is not free by its first use.

    The stream is periodic: unit g+n is unit g a trip (`wmmas`) later, in its issue, its first
    use and the last use of the unit whose slot it takes, so trip t is this trip shifted by
    t * wmmas and a slot is late in every trip or in none."""
    key = (side, vg, steps, buffers)
    if key in self._streams:
      return self._streams[key]
    uses = self.uses(side, vg)
    n, wmmas = len(uses), self.wmmas
    out = []
    for g, (first, _last) in enumerate(uses):
      issued = first
      if steps > 0:
        earlier, at = divmod(g - steps, n)
        issued = uses[at][0] + wmmas * earlier
      if buffers is not None:
        earlier, at = divmod(g - buffers, n)
        free = uses[at][1] + wmmas * earlier + 1
        if free > first:
          out = None
          break
        issued = max(issued, free)
      out.append((issued, first))
    self._streams[key] = out
    return out

  def _stream(self, side, vg, steps, buffers, trips=3):
    """`[(issued, first)]` WMMA positions of the units of `trips` consecutive trips."""
    trip = self._trip(side, vg, steps, buffers)
    if trip is None:
      return None
    return [(issued + shift, first + shift)
            for shift in range(0, trips * self.wmmas, self.wmmas) for issued, first in trip]


@dataclass(frozen=True)
class SideCost:
  regs: int
  exposed: float
  copies: int
  steps: int
  units: int     #: units (VG sub-units) loaded per trip, each paying the latency once
  #: `NestWalk.tdmWindow` of its tensor load plus the cycles its last read takes to return
  #: (`(free, need, ret)`), None without TDM
  tdm: tuple = None
  #: `regs` less the MX scale ring: the operand ring the tail loop's slab can reuse
  ring: int = 0
  #: One `(free, need, ret, share)` per storage region (`NestWalk.tdmWindows`): `share` is the
  #: part of the landing the region's load waits for.  Unsplit, the one region is `tdm` with all
  #: of it.  Empty without TDM.
  windows: tuple = ()


def tailSlabs(kernel):
  """VGPRs the tail loop's A and B slabs hold together: each operand's wave-tile tiles times
  its fragment registers (`resources.gprCount`'s tail slabs)."""
  pt = kernel["ProblemType"]
  slabs = 0
  for side, tiles in (("A", kernel["MIWaveTile"][0]), ("B", kernel["MIWaveTile"][1])):
    dataType = pt.get("DataType" + side) or pt["DataType"]
    slabs += max(1, int(tiles) * max(1, int(kernel["MIInputPerThread" + side])
                                     * dataType.numBytes() // 4))
  return slabs


def fragmentRegs(kernel, side):
  """VGPRs one WMMA input tile of `side` takes."""
  pt = kernel["ProblemType"]
  dataType = pt.get("DataType" + side) or pt["DataType"]
  return max(1, int(kernel["MIInputPerThread" + side]) * dataType.numBytes() // 4)


def ldsDepth(kernel, side):
  """The LDS buffers `side`'s tensor loads rotate through."""
  depth = int(kernel.get("LDSBuffer" + side, -1) or -1)
  return depth if depth > 0 else int(kernel.get("NumLdsBlk", 2) or 2)


def copyDepth(kernel, side):
  """K chunks ahead of its use `side`'s tensor load issues: `PrefetchGlobalRead`, the operand's
  own when stated."""
  depth = kernel.get("PrefetchGlobalRead" + side)
  if depth is None or int(depth) < 0:
    depth = kernel.get("PrefetchGlobalRead", 0)
  return max(0, int(depth or 0))


def stagedLead(kernel, shape, side, vg):
  """The most units (VG sub-units) `side`'s ds_loads run ahead of their first use, whatever
  PrefetchLocalRead asks.

  A ds_load can only read a K chunk whose tensor load an earlier trip issued, and that load
  issues `copyDepth` chunks ahead of its use: the reads reach one chunk less, counted in the
  units a trip loads.  An operand that keeps units across the trip may also read the chunk its
  own trip loads when the LDS ring is deeper than the load runs ahead, because that load then
  lands in a buffer no read of the trip still uses.

  The LoopModel decoder lowers a longer request to this without refusing it
  (`LoopModel.quantities.requested_read_ahead`, `_staged_prefetch_cap`), so the loop a longer
  PrefetchLocalRead names is this one's.
  """
  copy = copyDepth(kernel, side)
  chunks = copy if (not shape.reloads and ldsDepth(kernel, side) > copy) else copy - 1
  return max(0, chunks) * shape.residentTiles * max(1, int(vg)) // max(1, shape.unit)


def sideCost(kernel, walk, side, choice, costs, rho, mx, perPosition=0.0):
  """Tier 0: one operand's VGPRs and exposed ds latency per trip under `choice`, or None when
  its ring is too small to be correct (`NestWalk.distances`).

  The read-ahead priced is the one the code generator realizes: PrefetchLocalRead, no further
  than the chunk an earlier trip loaded (`stagedLead`) and no further than the ring's buffers,
  less the one in use in a rotating ring.

  `perPosition` is the trip's cycles per WMMA position when a bound stretches it past the WMMAs
  (`max(C_wmma, C_lds, bound) / wmmas`): a load then has that long per position to land.

  The MX scale ring is estimated at one VGPR per tile per buffer; θ's carrier packing and
  coverage-following depth can put it tens of VGPRs off either way, so the search replaces it
  with θ's count when it has the target (`search._ScaleRings`)."""
  shape = walk.shapes[side]
  pt = kernel["ProblemType"]
  dataType = pt.get("DataType" + side) or pt["DataType"]
  fragRegs = fragmentRegs(kernel, side)
  perBuffer = max(1, shape.unit // max(1, choice.vg))
  regs = perBuffer * choice.va * (fragRegs + (1 if mx else 0))
  bytesPerLane = max(4, min(16, int(kernel.get("LocalReadVectorWidth" + side, 4) or 4)
                         * dataType.numBytes()))
  perTile = max(1, ceil(fragRegs * 4 / bytesPerLane))
  # The unit's own drain is a floor; under the loop's load the effective latency dominates it.
  waves = max(1, int(kernel.get("NumThreads", 128)) // int(kernel.get("WavefrontSize", 32)))
  drain = drainLatency(costs, costs.dsLoadLatency(bytesPerLane), perBuffer * perTile, waves,
                       bytesPerLane)
  latency = max(costs.dsEffectiveLatency, drain)
  steps = min(choice.plr, stagedLead(kernel, shape, side, choice.vg))
  # A ring reads no further ahead than its buffers; a rotating one keeps one for the unit in use.
  steps = max(0, min(steps, choice.va if choice.clr else choice.va - 1))
  perWmma = max(wmmaCycles(kernel, costs), perPosition)
  # A resident (CLR 1) ring holds one slot per unit of the trip, and the next trip reloads each
  # into the same registers: its VA slots are a ring the walk goes round once a trip.
  buffers = choice.va
  distances = walk.distances(side, choice.vg, steps, buffers)
  if distances is None:
    return None
  exposed = walk.exposure(side, choice.vg, steps, buffers, latency, perWmma)
  from math import gcd
  # A trip walks one ring position per unit it loads, VG sub-units included, as θ's period does.
  copies = 1 if choice.clr else choice.va // gcd(choice.va, max(1, len(distances)))
  window, windows = None, ()
  if kernel.get("enableTDM" + side):
    regions = walk.tdmWindows(side, choice.vg, steps, buffers, ldsDepth(kernel, side))
    if regions:
      ret = drain + costs.barrierSignalToWait
      window = (max(free for free, _need in regions), min(need for _free, need in regions), ret)
      windows = regionWindows(regions, ret)
  return SideCost(regs, exposed, copies, steps, len(distances), window,
                  perBuffer * choice.va * fragRegs, windows)


def regionWindows(regions, ret):
  """`SideCost.windows` from `NestWalk.tdmWindows`: the regions' loads leave the TDM in the order
  they may issue, so the k-th to issue of n has landed after k/n of the side's transfer."""
  order = sorted(range(len(regions)), key=lambda i: regions[i])
  share = {index: (rank + 1) / float(len(regions)) for rank, index in enumerate(order)}
  return tuple(regions[i] + (ret, share[i]) for i in range(len(regions)))


def multicastMerge(kernel, costs, tc):
  """Workgroups one memory return of `tc`'s tile serves under multicast: the cluster's
  workgroups along the other tile dimension ask for the same tile, and a return is shared by at
  most `multicastMergeMax` of them, so 8 take two returns and merge 4 to one.  1 without
  multicast."""
  if not kernel.get("Multicast"):
    return 1.0
  cluster = list(kernel.get("ClusterDim") or [1, 1])
  asking = max(1, int(cluster[1 - int(kernel["ProblemType"]["Tile" + tc])]))
  return asking / float(-(-asking // max(1, int(costs.multicastMergeMax))))


def memoryTripCycles(kernel, costs, problems):
  """Cycles one trip's tiles take to reach the workgroups, at the chip's rates: the largest over
  `problems` (size tuples in the problem's index order), 0 without them.

  Every running workgroup (one per CU, at most the grid) loads its own A and B tile each trip.
  Two rates bound that traffic, and the slower one is the trip:

  - What the cache under the workgroups delivers, `l2BytesPerCycle`, on every tile a workgroup
    asks for; multicast merges the cluster's requests for one tile (`multicastMerge`).
  - What DRAM streams, `dramBytesPerCycle`, on the tiles that differ: workgroups of one grid row
    load the same A tile and those of one column the same B tile, and the cache fetches each
    once.  A grid one tile wide (the 16-row mab problems) shares only its small operand and is
    DRAM-bound; a square grid shares both and is bound by the cache.

  On gfx1250 one kernel's trip follows the workgroups running until the cache's rate is reached,
  which is above DRAM's (`hw.calibration["l2BytesPerCycle"]`)."""
  if not problems:
    return 0.0
  pt = kernel["ProblemType"]
  depthU = int(kernel["DepthU"])
  tileBytes, delivered = {}, 0.0
  for tc in ("A", "B"):
    tile = int(kernel["MacroTile" + tc]) * depthU
    dataType = pt.get("DataType" + tc) or pt["DataType"]
    nbytes = tile * dataType.numBytes()
    block = pt.get("MXBlock" + tc)
    if block:
      scale = pt.get("DataTypeMXS" + tc)
      nbytes += tile / float(block) * (scale.numBytes() if scale is not None else 1)
    tileBytes[tc] = nbytes
    delivered += nbytes / multicastMerge(kernel, costs, tc)
  worst = 0.0
  for sizes in problems:
    along = [-(-int(sizes[index]) // int(kernel[macro]))
             for index, macro in ((pt["Index0"], "MacroTile0"), (pt["Index1"], "MacroTile1"))]
    batches = 1
    for index in pt.get("IndicesBatch", ()):
      batches *= int(sizes[index])
    running = min(along[0] * along[1] * batches, costs.cuCount)
    # The tiles of `tc` that differ among the running workgroups: one per tile of its own
    # dimension and batch.
    distinct = sum(tileBytes[tc] * min(running, along[int(pt["Tile" + tc])] * batches)
                   for tc in ("A", "B"))
    worst = max(worst, delivered * running / costs.l2BytesPerCycle,
                distinct / costs.dramBytesPerCycle)
  return worst


def memoryTripBound(kernel, costs, problems):
  """The shortest trip memory allows (`memoryTripCycles`), plus the barrier chain the stream
  idles through between a set's loads: a set drained every trip stops the stream for
  `tdmTripSync`, while one split into n regions keeps another region streaming, so about 1/n of
  it shows."""
  stream = memoryTripCycles(kernel, costs, problems)
  if not stream:
    return 0.0
  from ...TDMSplit import set_regions
  regions = max([set_regions(kernel, tc) for tc in ("A", "B") if kernel.get("enableTDM" + tc)] or [1])
  return stream + costs.tdmTripSync / float(regions)


def reducedHandshakes(kernel, costs, wmmaCycles, dsLoads):
  """Whether StinkyTofu gives the steady loop the reduced cluster-handshake cadence: the module
  option `ReduceClusterBarrierPerLoop` when set (>0 on, 0 off), else its heuristic
  (`SchedulingKnobHeuristics.cpp`): the body's WMMA cycles over `reducedHandshakeWmmaCycles`
  with at least `reducedHandshakeWmmaPerDsLoad` of them per ds_load."""
  from ....Common.GlobalParameters import globalParameters
  options = dict(globalParameters.get("StinkyTofuModuleOptions") or {})
  options.update(kernel.get("_StinkyTofuParameters") or {})
  option = int(options.get("ReduceClusterBarrierPerLoop", -1))
  if option >= 0:
    return option > 0
  return (wmmaCycles > costs.reducedHandshakeWmmaCycles and dsLoads > 0
          and wmmaCycles // dsLoads >= costs.reducedHandshakeWmmaPerDsLoad)


def clusterHandshakes(kernel, costs, cWmma, dsLoads, copies, trip):
  """Cluster handshakes per trip StinkyTofu's `InsertClusterBarrierPass` gives the steady loop.

  Rule 3 gives every tensor load in the loop a handshake (loads sharing one workgroup signal share
  it, which the nest cannot place, so each load counts).  Under the reduced cadence a body gets
  `max(1, ceil(period / reducedHandshakeIntervalCycles))` of those, the period being its `copies`
  trips of `trip` cycles (`max(C_wmma, C_lds)`, which StinkyTofu's estimate follows).  This
  charges the rate, `trip / reducedHandshakeIntervalCycles` but at least one a body: the ceiling's
  rounding would otherwise pay a longer body for nothing (117 copies a hair under 3).  A kernel
  without cluster barriers has none.  Unless `costs.creditReducedHandshakes`, the reduced cadence
  is charged as Rule 3's, one a load: fewer handshakes let a cluster's workgroups drift apart,
  and what that costs depends on where the handshakes fall, which the nest cannot place."""
  if not kernel.get("ClusterBarrier"):
    return 0.0
  copies = max(1, int(copies))
  loads = tensorLoads(kernel)
  if costs.creditReducedHandshakes and reducedHandshakes(kernel, costs, cWmma * copies,
                                                         dsLoads * copies):
    return min(float(loads), max(1.0 / copies, trip / float(costs.reducedHandshakeIntervalCycles)))
  return float(loads)


def orderCore(kernel, walk, costs):
  """Tier 0: `(C_wmma, C_lds, rho, ds_loads)` for one loop order -- the same for every register
  choice, because each presence tile is loaded once."""
  pt = kernel["ProblemType"]
  mx = bool(pt.get("MXBlockA") or pt.get("MXBlockB"))
  cWmma = walk.wmmas * wmmaCycles(kernel, costs)
  loads = 0
  for side in ("A", "B"):
    shape = walk.shapes[side]
    dataType = pt.get("DataType" + side) or pt["DataType"]
    fragRegs = max(1, int(kernel["MIInputPerThread" + side]) * dataType.numBytes() // 4)
    bytesPerLane = max(4, min(16, int(kernel.get("LocalReadVectorWidth" + side, 4) or 4)
                           * dataType.numBytes()))
    loads += shape.residentTiles * max(1, ceil(fragRegs * 4 / bytesPerLane))
    if mx and pt.get("MXBlock" + side):
      loads += max(1, shape.residentTiles // 2)
  cLds = loads * costs.dsCyclesPerLoad
  rho = min(0.95, cLds / float(max(cWmma, cLds, 1)))
  return cWmma, cLds, rho, loads
