# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LoopModelAutoSelect on the hand-tuned MX-F8 kernel (`loopmodel_mxf8_autoselect.yaml`).

The tuned kernel's numbers are measured, not modelled: its emitted kernel uses 1023 VGPRs after
allocation (the search's lower bound is 1020), a ring one buffer shorter than
`VgprAllocA=3` overwrites a tile a WMMA still reads, and GIR refuses exactly those rings.
"""

import copy
import dataclasses
import os
from collections import Counter

import pytest

from tensilelite.Components.LoopModel.Auto import evaluate, hw, perf, resources, search, space

pytestmark = pytest.mark.unit

_ARCH = "gfx1250"
_CONFIG = os.path.join(
    os.path.dirname(__file__), "characterization", "_codegen", "data", "test_data",
    "_designed", "gfx1250", "loopmodel_mxf8_autoselect.yaml")
_TUNED_ORDER = space.OrderChoice(inner=2, outer=3, factorM=2, factorN=2, factorK=1)
_TUNED = space.RegisterChoice(space.SideChoice(2, 0, 1, 3), space.SideChoice(1, 0, 1, 2))
_SEARCHED_FREE = set(space.ORDER_PARAMS) | set(space.SIDE_REGISTER_PARAMS)


def _derive(path):
  from config_harness import derive_states
  return derive_states(path, arch=_ARCH, limit_solutions=None)


def _asm_caps():
  from toolchain_test_helpers import toolchain_for
  return next(iter(toolchain_for(_ARCH)[1].values())).asmCaps


@pytest.fixture(scope="module")
def tuned():
  states = _derive(_CONFIG)
  assert len(states) == 1
  return dict(states[0])


@pytest.fixture(scope="module")
def default_search(tuned):
  return search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps())


@pytest.fixture(scope="module")
def all_candidates(tuned):
  return search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps(), perOrder=None,
                       band=float("inf"))


@pytest.fixture(scope="module")
def tier0_uncapped(tuned):
  budget = hw.GFX1250.maxVgpr - resources.fixedVgpr(tuned, hw.GFX1250) - 640
  ranked, _rejected, _examples = search._tier0(tuned, _SEARCHED_FREE, hw.GFX1250, budget,
                                               asmCaps=_asm_caps(), maxCopies=None)
  return ranked


@pytest.fixture(scope="module")
def auto_select_1(tmp_path_factory):
  return _derive(_free_config(tmp_path_factory.mktemp("auto1"), 1))


def _walk(state, order=_TUNED_ORDER):
  kernel, reason = evaluate.applyOrder(state, order)
  assert kernel is not None, reason
  return kernel, perf.NestWalk(kernel, space.registerShapes(kernel))


def test_the_nest_walk_finds_where_each_unit_is_first_and_last_used(tuned):
  kernel, walk = _walk(tuned)
  assert kernel["LoopOrder"] == "KKNMNM"
  assert walk.wmmas == 160
  # A's unit (Mi) comes back for the second No; B's (Ni) is used once per Mo pair.
  assert walk.uses("A", 1) == [(0, 59), (20, 79), (80, 139), (100, 159)]
  assert walk.uses("B", 1) == [(0, 39), (40, 79), (80, 119), (120, 159)]


def test_a_ring_too_short_for_the_walk_is_refused_as_gir_refuses_it(tuned):
  _kernel, walk = _walk(tuned)
  assert walk.distances("A", 1, 2, 3) == [80, 40, 80, 40]
  # PLR 1 of two buffers: each refill waits for its slot's last reader, 20 WMMAs ahead of use.
  assert walk.distances("A", 1, 1, 2) == [20, 20, 20, 20]
  # One buffer, or 1-tile sub-units in 5: a slot is refilled before its tile's second use.
  assert walk.distances("A", 1, 0, 1) is None
  assert walk.distances("A", 4, 4, 5) is None
  assert walk.distances("B", 1, 1, 2) == [40, 40, 40, 40]


def test_a_resident_ring_reloads_its_slots_every_trip(tuned):
  _kernel, walk = _walk(tuned)
  # A's four units, (0-59), (20-79), (80-139), (100-159), held resident: VA 4, one slot each.
  # Read 4 units ahead, the next trip's loads would issue a whole trip early; each waits instead
  # for its own unit's last read this trip, 100 WMMAs before its first use next trip.
  assert walk.distances("A", 1, 4, None) == [160] * 4
  assert walk.distances("A", 1, 4, 4) == [100] * 4


def test_a_stretched_trip_gives_the_loads_longer_to_land(tuned):
  kernel, walk = _walk(tuned)
  _cWmma, _cLds, rho, _loads = perf.orderCore(kernel, walk, hw.GFX1250)
  short = space.SideChoice(1, 0, 1, 2)
  wmma = perf.sideCost(kernel, walk, "A", short, hw.GFX1250, rho, True)
  # The 1497-cycle trip bound over 160 WMMAs: 9.4 cycles a position, not the WMMA's 8.
  stretched = perf.sideCost(kernel, walk, "A", short, hw.GFX1250, rho, True, 1497.2 / 160)
  assert wmma.exposed > 0 and stretched.exposed < wmma.exposed


def test_a_burst_of_late_refills_waits_about_one_latency(tuned):
  # KNNMM sweeps A's four Mo units every N step, so a ring of four has no slot to read the
  # next K step ahead into: all four refills land 6 WMMAs before use, issued 2 WMMAs apart.
  kernel, walk = _walk(tuned, space.OrderChoice(inner=2, outer=0, factorM=4, factorN=2,
                                                factorK=1))
  assert kernel["LoopOrder"] == "KNM"
  assert walk.distances("A", 1, 3, 4) == [6] * 8
  latency, perWmma = 300.0, 8.0
  # The first refill of each K step waits; the next three drain through that wait.
  assert walk.exposure("A", 1, 3, 4, latency, perWmma) == 2 * (latency - 6 * perWmma)
  # Refills far enough ahead expose nothing, the same as their distances say.
  _kernel, tunedWalk = _walk(tuned)
  assert tunedWalk.exposure("A", 1, 2, 3, latency, perWmma) == 0.0


def _streamByUnit(walk, side, vg, steps, buffers, trips=3):
  uses = walk.uses(side, vg)
  n = len(uses)

  def at(g):
    first, last = uses[g % n]
    return first + walk.wmmas * (g // n), last + walk.wmmas * (g // n)

  out = []
  for g in range(trips * n):
    first = at(g)[0]
    issued = at(g - steps)[0] if steps > 0 else first
    if buffers is not None:
      free = at(g - buffers)[1] + 1
      if free > first:
        return None
      issued = max(issued, free)
    out.append((issued, first))
  return out


def _exposureByUnit(stream, latency, perWmma):
  n = len(stream) // 3
  waits, total = [], 0.0
  for issued, first in stream:
    before = sum(wait for at, wait in waits if at < issued)
    wait = max(0.0, issued * perWmma + before + latency - (first * perWmma + total))
    waits.append((first, wait))
    total += wait
  return sum(wait for _at, wait in waits[2 * n:])


def _tdmWindowsByUnit(walk, side, vg, steps, buffers, depth):
  chunk = depth + 1
  stream = _streamByUnit(walk, side, vg, steps, buffers, chunk + 1)
  if not stream:
    return None
  regions = walk.unitRegions(side, vg)
  n = len(regions)
  issued = [at for at, _first in stream]
  start = chunk * walk.wmmas
  windows = []
  for region in sorted(set(regions)):
    units = [i for i in range(n) if regions[i] == region]
    need = min(issued[chunk * n + i] for i in units)
    free = max(issued[(chunk - depth) * n + i] for i in units)
    windows.append((free - start, need - start))
  return windows


def test_the_walk_prices_a_stream_exactly_as_summing_unit_by_unit(tuned):
  # Every nest of the tuned kernel, every ring the search offers and some it refuses: one trip
  # shifted gives the trips laid out unit by unit, and the prefix-summed exposure is the
  # unit-by-unit sum to the last bit, refusals included.
  compared = 0
  walks = [walk for state in (tuned, dict(tuned, TDMSplitA=1, TDMSplitB=1))
           for _order, _kernel, walk in search._walks(state, _SEARCHED_FREE, Counter(), {})]
  assert any(len(set(walk.unitRegions("A", 1))) > 1 for walk in walks)
  for walk in walks:
    for side in "AB":
      for vg in (1, 2, 4):
        if not walk.uses(side, vg):
          continue
        for steps in range(6):
          for buffers in (None,) + tuple(range(1, 9)):
            for trips in (3, 5):
              assert walk._stream(side, vg, steps, buffers, trips) == \
                _streamByUnit(walk, side, vg, steps, buffers, trips)
            stream = _streamByUnit(walk, side, vg, steps, buffers)
            n = len(walk.uses(side, vg))
            assert walk.distances(side, vg, steps, buffers) == (
              None if stream is None else [first - issued for issued, first in stream[2 * n:]])
            for depth in (1, 2, 3):
              assert walk.tdmWindows(side, vg, steps, buffers, depth) == \
                _tdmWindowsByUnit(walk, side, vg, steps, buffers, depth)
            for latency, perWmma in ((300.0, 8.0), (1267.2, 9.357), (97.0, 3.1)):
              expected = None if stream is None else _exposureByUnit(stream, latency, perWmma)
              assert walk.exposure(side, vg, steps, buffers, latency, perWmma) == expected
              compared += expected is not None and expected > 0
  assert compared > 100


def test_a_rotating_ring_is_offered_only_longer_than_its_read_ahead(tuned):
  kernel, walk = _walk(tuned)
  for side in "AB":
    choices = space.sideChoices(walk.shapes[side], side, _SEARCHED_FREE, kernel)
    assert choices
    # A free ClusterLocalRead is searched as 0 only: a resident ring is the rotating ring with
    # one buffer per unit of the trip, which the free VgprAlloc reaches.
    assert all(c.clr == 0 and c.va > c.plr for c in choices), side
  # B at PLR 2 / VA 2 reads a tile its slot no longer holds (GIR: WRONG SOURCE).
  assert space.SideChoice(2, 0, 1, 2) not in space.sideChoices(
      walk.shapes["B"], "B", _SEARCHED_FREE, kernel)
  # Stated by the config, PLR = VA is kept for Solution and GIR to judge.
  pinned = dict(kernel, PrefetchLocalReadB=2, VgprAllocB=2, ClusterLocalReadB=0, VgprGroupB=1)
  free = _SEARCHED_FREE - {"PrefetchLocalReadB", "VgprAllocB", "ClusterLocalReadB", "VgprGroupB"}
  assert space.sideChoices(walk.shapes["B"], "B", free, pinned) == [space.SideChoice(2, 0, 1, 2)]


def test_a_free_read_ahead_stops_at_the_chunk_an_earlier_trip_loaded(tuned):
  kernel, walk = _walk(tuned, space.OrderChoice(inner=1, outer=1, factorM=2, factorN=2, factorK=2))
  assert kernel["LoopOrder"] == "MKNKMN" and kernel["PrefetchGlobalRead"] == 2
  shape = walk.shapes["A"]
  # A loads four units a trip and the prologue warms one trip, so PLR names at most four.  The
  # tensor load issues two K chunks ahead, so a read reaches the one chunk an earlier trip
  # loaded: also four units.
  assert (shape.capBase, len(walk.uses("A", 1))) == (4, 4)
  assert perf.stagedLead(kernel, shape, "A", 1) == 4
  assert perf.stagedLead(kernel, shape, "A", 2) == 8
  choices = space.sideChoices(shape, "A", _SEARCHED_FREE, kernel)
  assert max(c.plr for c in choices if c.vg == 1) == 4
  assert max(c.plr for c in choices if c.vg == 2) == 8
  # The ring with one buffer per unit of the trip (what ClusterLocalRead 1 states) is offered as
  # a rotating ring, with a read-ahead short of its length like any other.
  whole = shape.residentTiles // shape.unit
  assert space.SideChoice(whole - 1, 0, 1, whole) in choices
  assert space.SideChoice(whole, 0, 1, whole) not in choices
  resident = dict(kernel, NumLdsBlk=3)
  assert perf.stagedLead(resident, shape, "A", 1) == 8
  # Stated resident, it follows the same rule: one of its slots is in use.
  stated = space.sideChoices(shape, "A", _SEARCHED_FREE - {"ClusterLocalReadA"},
                             dict(resident, ClusterLocalReadA=1))
  assert {c.clr for c in stated} == {1}
  assert max(c.plr for c in stated if c.vg == 1) == whole - 1
  rho = perf.orderCore(kernel, walk, hw.GFX1250)[2]
  assert perf.sideCost(resident, walk, "A", space.SideChoice(8, 1, 1, 4), hw.GFX1250, rho,
                       True).steps == 4
  # A load issued further ahead stages more; the operand's own PrefetchGlobalRead counts.
  assert perf.stagedLead(dict(kernel, PrefetchGlobalRead=3), shape, "A", 1) == 8
  assert perf.stagedLead(dict(kernel, PrefetchGlobalReadA=1, LDSBufferA=1), shape, "A", 1) == 0
  # A keeps units across the trip, so with an LDS buffer more than the load runs ahead its reads
  # may also reach the chunk this trip loads: that load lands in a buffer no read of the trip
  # uses.
  assert not shape.reloads
  assert perf.stagedLead(dict(kernel, NumLdsBlk=3), shape, "A", 1) == 8
  assert perf.stagedLead(dict(kernel, PrefetchGlobalReadA=1), shape, "A", 1) == 4
  # Stated past the staged chunk (within the cap), PLR is kept for the code generator to lower:
  # one chunk ahead into a single LDS buffer, nothing is staged ...
  shallow = dict(kernel, PrefetchGlobalReadA=1, LDSBufferA=1)
  stated = space.SideChoice(3, 0, 1, 4)
  pinned = dict(shallow, PrefetchLocalReadA=3, VgprAllocA=4, ClusterLocalReadA=0, VgprGroupA=1)
  free = _SEARCHED_FREE - {"PrefetchLocalReadA", "VgprAllocA", "ClusterLocalReadA", "VgprGroupA"}
  assert space.sideChoices(shape, "A", free, pinned) == [stated]
  # ... and tier 0 prices the loop it lowers to, PLR 0 in the same ring.
  asked = perf.sideCost(shallow, walk, "A", stated, hw.GFX1250, rho, True)
  assert asked is not None and asked.steps == 0
  assert asked == perf.sideCost(shallow, walk, "A", space.SideChoice(0, 0, 1, 4), hw.GFX1250, rho,
                                True)
  # Past the cap (one trip), a stated PLR is not offered.
  over = dict(kernel, PrefetchLocalReadA=6, VgprAllocA=7, ClusterLocalReadA=0, VgprGroupA=1)
  assert space.sideChoices(shape, "A", free, over) == []


def _dials_from_shapes(kernel, shapes):
  """The per-operand (PLR, CLR, VG, VA) `quantities.solution_dials` resolves, derived from the
  search's `space.registerShapes` instead of its own walk."""
  def value(name, default=-1):
    result = kernel.get(name, default)
    return int(default) if result is None else int(result)

  requested = max(0, value("PrefetchLocalRead", 0))
  scalarClr = max(0, value("ClusterLocalRead", 0))
  out = {}
  for side in ("A", "B"):
    shape = shapes[side]
    explicitVa = value("VgprAlloc" + side) != -1
    vg = max(1, value("VgprGroup" + side, 1))
    cap = max(1, shape.capBase * vg)
    plr = value("PrefetchLocalRead" + side)
    plr = min(requested, cap) if plr == -1 else plr
    clr = value("ClusterLocalRead" + side)
    auto = clr == -1
    if auto:
      clr = 0 if explicitVa else scalarClr
    if shape.reloads and auto and not explicitVa:
      clr = 1
    va = value("VgprAlloc" + side)
    if (auto and explicitVa and shape.residentTiles % shape.unit == 0
        and va == max(1, shape.residentTiles // shape.unit * vg)):
      clr = 1
    if va == -1:
      if clr == 0:
        if shape.splitUnit > 1 or vg > 1:
          va = plr + 1
        else:
          want = max(plr + 1, shape.foldFloor)
          va = next((width for width in range(want, shape.positions + 1)
                     if shape.positions % width == 0), shape.positions)
      else:
        va = max(1, shape.residentTiles // shape.unit * vg)
    out[side] = (max(0, plr), max(0, clr), vg, int(va))
  return out


def test_register_shapes_give_the_dials_solution_derives(tuned):
  # `space.registerShapes` restates the walk of `quantities.solution_dials`, which keeps its
  # facts to itself.  On every nest of the tuned kernel, with the registers left to derive and
  # with each of them stated in turn, the dials that follow from the shapes are Solution's.
  from tensilelite.Components.LoopModel import Order
  from tensilelite.LoopModel.quantities import solution_dials

  auto = {name: -1 for name in space.SIDE_REGISTER_PARAMS}
  checked = 0
  resident = rotating = 0
  for order, kernel, walk in search._walks(tuned, _SEARCHED_FREE, Counter(), {}):
    shapes = space.registerShapes(kernel)
    assert shapes == walk.shapes
    for scalarPlr in (0, 1, 3):
      for stated in ({}, {"VgprGroupA": shapes["A"].unit}, {"VgprAllocB": 2},
                     {"ClusterLocalReadA": 0}, {"ClusterLocalReadB": 1},
                     {"PrefetchLocalReadA": shapes["A"].capBase}):
        state = dict(kernel, **auto)
        state.update(stated, PrefetchLocalRead=scalarPlr, ClusterLocalRead=0)
        if stated.get("VgprGroupA", 1) > space.MAX_VG:
          continue
        try:
          expected = solution_dials(state, Order.axes(state))
        except RuntimeError:
          # A resident ring whose tiles do not divide into units: no dials to compare.
          continue
        ours = _dials_from_shapes(state, shapes)
        assert ours == {side: dials[:4] for side, dials in expected["operands"].items()}, \
            (kernel["LoopOrder"], scalarPlr, stated)
        checked += 1
        resident += any(dials[1] == 1 for dials in ours.values())
        rotating += any(dials[1] == 0 for dials in ours.values())
  # Both kinds of ring were derived, on many nests.
  assert checked > 100 and resident and rotating


def test_the_staged_read_ahead_is_the_one_theta_realizes(tuned):
  from tensilelite.LoopModel import quantities
  asmCaps = _asm_caps()
  # The tuned kernel's tensor loads issue two K chunks ahead, which stages one trip: exactly
  # the cap.  One chunk ahead, an operand that re-reads its set every trip has nothing staged
  # and the load shortens its read-ahead; three ahead, the cap does.
  assert tuned["PrefetchGlobalRead"] == 2
  for depth in (1, 2, 3):
    state = dict(tuned, PrefetchGlobalRead=depth)
    checked = shortened = 0
    for order, kernel, walk in search._walks(state, _SEARCHED_FREE, Counter(), {}):
      for side, other in (("A", "B"), ("B", "A")):
        shape = walk.shapes[side]
        partner = space.SideChoice(0, 0, 1, max(1, walk.shapes[other].positions))
        for vg in space._divisors(shape.unit, space.MAX_VG):
          # PLR at the most the nest lets it name, in a ring long enough to hold it.
          cap = max(1, shape.capBase * vg)
          named = space.SideChoice(cap, 0, vg, cap + 1)
          registers = (space.RegisterChoice(named, partner) if side == "A"
                       else space.RegisterChoice(partner, named))
          ev = evaluate.exact(state, order, registers, hw.GFX1250, asmCaps, orderedKernel=kernel)
          if ev.theta is None:
            continue
          realized = quantities.requested_read_ahead(ev.theta, ev.theta.op(side), ev.S)
          assert realized == min(cap, perf.stagedLead(ev.kernel, shape, side, vg)), \
              (depth, kernel["LoopOrder"], side, vg)
          checked += 1
          shortened += realized < cap
    assert checked > 100, depth
    if depth == 1:
      assert 0 < shortened < checked
    else:
      assert shortened == 0, depth


def _one_k_iteration(tmp_path, m, n, autoSelect=0):
  """The unit-test config at an `m` x `n` tile and LoopIters 1, every searched parameter free."""
  changes = {name: [-1] for name in _SEARCHED_FREE}
  # The config's VectorWidthA 8 needs M to be a multiple of 8.
  changes.update(MatrixInstruction=[[16, 16, 128, 1, 1, m, n, 2, 2]], DepthU=[128],
                 VectorWidthA=[-1], VectorWidthB=[-1])
  return _with_forks(tmp_path, "tile%dx%d.yaml" % (m, n), changes, autoSelect)


def _unstepped(side):
  return space.RegisterShape(side=side, unit=1, splitUnit=1, capBase=1, reloads=False,
                             positions=1, foldFloor=1, residentTiles=1)


@pytest.mark.parametrize("side,m,n", [("A", 1, 8), ("A", 1, 2), ("B", 8, 1), ("B", 2, 1)])
def test_an_operand_the_nest_never_steps_holds_one_tile(tmp_path, side, m, n):
  # One tile and one K iteration leave the operand no axis to vary over: a unit of one tile,
  # read once a trip.  Its dials are Solution's and its read-ahead is the one θ realizes.
  from tensilelite.Components.LoopModel import Order
  from tensilelite.LoopModel import quantities

  states = _derive(_one_k_iteration(tmp_path, m, n))
  assert len(states) == 1
  tile = dict(states[0])
  walks = search._walks(tile, _SEARCHED_FREE, Counter(), {})
  assert walks
  asmCaps = _asm_caps()
  other = "B" if side == "A" else "A"
  auto = {name: -1 for name in space.SIDE_REGISTER_PARAMS}
  for order, kernel, walk in walks:
    shape = walk.shapes[side]
    assert shape == _unstepped(side), kernel["LoopOrder"]
    assert walk.shapes[other].varying
    assert walk.uses(side, 1) == [(0, walk.wmmas - 1)]

    for scalarPlr in (0, 1, 3):
      for stated in ({}, {"VgprAlloc" + side: 2}, {"ClusterLocalRead" + side: 0},
                     {"ClusterLocalRead" + side: 1}):
        state = dict(kernel, **auto)
        state.update(stated, PrefetchLocalRead=scalarPlr, ClusterLocalRead=0)
        expected = quantities.solution_dials(state, Order.axes(state))["operands"][side][:4]
        assert _dials_from_shapes(state, walk.shapes)[side] == expected, (scalarPlr, stated)

    named = space.SideChoice(1, 0, 1, 2)
    partner = space.SideChoice(0, 0, 1, walk.shapes[other].positions)
    registers = (space.RegisterChoice(named, partner) if side == "A"
                 else space.RegisterChoice(partner, named))
    for depth in (1, 2):
      state = dict(tile, PrefetchGlobalRead=depth)
      ordered, reason = evaluate.applyOrder(state, order)
      assert ordered is not None, reason
      ev = evaluate.exact(state, order, registers, hw.GFX1250, asmCaps, orderedKernel=ordered)
      assert ev.theta is not None, (kernel["LoopOrder"], depth)
      realized = quantities.requested_read_ahead(ev.theta, ev.theta.op(side), ev.S)
      assert realized == min(1, perf.stagedLead(ev.kernel, shape, side, 1)), depth


@pytest.mark.parametrize("m,n", [(1, 8), (8, 1)], ids=["A", "B"])
def test_auto_select_picks_kernels_for_a_tile_with_an_unstepped_operand(tmp_path, m, n):
  states = _derive(_one_k_iteration(tmp_path, m, n, autoSelect=2))
  assert len(states) == 2
  chosen = [tuple(int(state[name]) for name in sorted(_SEARCHED_FREE)) for state in states]
  assert len(set(chosen)) == 2 and all(-1 not in values for values in chosen)


@pytest.mark.parametrize("mx", [False, True], ids=["f8", "mxf8"])
def test_auto_select_picks_kernels_for_the_lsu2_mab_tile(tmp_path, mx):
  # The tile, workgroup and DepthU of perf_yamls/gfx1250/mab/{f8,mxf8}_tn_mab.yaml: LocalSplitU 2
  # halves DepthU 256 to one K iteration, and M = 1 then leaves A no axis to step.
  from tensilelite import LibraryIO
  import yaml

  def config(name, autoSelect):
    path = _with_forks(tmp_path, name, {
        **{free: [-1] for free in _SEARCHED_FREE}, "WorkGroup": [[16, 16, 2]], "DepthU": [256],
        "MatrixInstruction": [[16, 16, 128, 1, 1, 1, 8, 1, 2]],
        "VectorWidthA": [-1], "VectorWidthB": [-1]}, autoSelect)
    if not mx:
      loaded = LibraryIO.read(path)
      problemType, group = loaded["BenchmarkProblems"][0]
      for key in ("MXBlockA", "MXBlockB", "DataTypeMXSA", "DataTypeMXSB"):
        del problemType[key]
      group["ForkParameters"] = [entry for entry in group["ForkParameters"]
                                 if not any("MXS" in key for key in entry)]
      with open(path, "w") as handle:
        yaml.safe_dump(loaded, handle, default_flow_style=None)
    return path

  states = _derive(config("free.yaml", 0))
  assert len(states) == 1
  tile = dict(states[0])
  assert tile["LocalSplitU"] == 2 and bool(tile["ProblemType"]["MXBlockA"]) == mx
  assert (tile["MIWaveTile"], tile["LoopIters"]) == ([1, 8], 1)
  assert space.registerShapes(tile)["A"] == _unstepped("A")

  chosen = _derive(config("auto.yaml", 2))
  assert len(chosen) == 2
  assert all(int(state[name]) != -1 for state in chosen for name in _SEARCHED_FREE)


@pytest.mark.parametrize("depthU,reason", [(128, "the trip is one WMMA"),
                                           (256, "K is the innermost axis")])
def test_auto_select_drops_a_1x1_tile_without_crashing(tmp_path, capfd, depthU, reason):
  # No M or N axis steps, so no nest has one innermost: nothing is picked, at any LoopIters.
  from tensilelite import LibraryIO
  import yaml
  path = _one_k_iteration(tmp_path, 1, 1, autoSelect=2)
  config = LibraryIO.read(path)
  for entry in config["BenchmarkProblems"][0][1]["ForkParameters"]:
    if "DepthU" in entry:
      entry["DepthU"] = [depthU]
  with open(path, "w") as handle:
    yaml.safe_dump(config, handle, default_flow_style=None)
  assert _derive(path) == []
  captured = capfd.readouterr()
  assert reason in captured.out + captured.err


def test_a_trip_of_one_wmma_is_refused_with_its_reason(tmp_path):
  # Neither operand steps: both shapes exist, and the search says why it ranks nothing.
  states = _derive(_one_k_iteration(tmp_path, 1, 1))
  assert len(states) == 1
  state = dict(states[0])
  assert space.registerShapes(state) == {side: _unstepped(side) for side in ("A", "B")}
  rejected, examples = Counter(), {}
  assert search._walks(state, _SEARCHED_FREE, rejected, examples) == []
  assert rejected["order"] and "the trip is one WMMA" in examples["order"]


def test_no_nest_has_k_as_its_innermost_axis(tuned):
  from collections import Counter
  rejected, examples = Counter(), {}
  walks = search._walks(tuned, _SEARCHED_FREE, rejected, examples)
  innermost = Counter([(name[0], extent) for name, extent in walk.axes if extent > 1][-1][0]
                      for _order, _kernel, walk in walks)
  assert innermost == {"M": 56, "N": 56}
  assert rejected["order"] and "K is the innermost axis" in examples["order"]
  # K last in the word, but LoopIters 2 = Ko2 x Ki1 leaves N the innermost axis that varies,
  # so the search keeps it.
  kernel, walk = _walk(tuned, space.OrderChoice(inner=3, outer=3, factorM=1, factorN=1,
                                                 factorK=2))
  assert kernel["LoopOrder"] == "KMNMNK" and walk.axes[-1] == ("Ki", 1)
  assert [name for name, extent in walk.axes if extent > 1][-1] == "Ni"


def test_a_nest_is_represented_by_a_spelling_without_an_extent_1_axis(tuned):
  from collections import Counter
  walks = search._walks(tuned, _SEARCHED_FREE, Counter(), {})
  nests = [tuple((name[0], extent) for name, extent in walk.axes if extent > 1)
           for _order, _kernel, walk in walks]
  assert len(nests) == len(set(nests)) == 112
  degenerate = [kernel["LoopOrder"] for _order, kernel, walk in walks
                if any(extent == 1 for _name, extent in walk.axes)]
  # Only the nests no clean spelling reaches stay degenerate: with LoopIters 2, any word with
  # two K letters splits K into 2 x 1.
  assert len(degenerate) == 16
  assert all(word.count("K") == 2 for word in degenerate)
  # MMKNKN (M1, N10, K1) walks Mi8 Ko2 No2 Ki1 Ni5; MKN walks the same tiles cleanly.
  axes = [(kernel["LoopOrder"], walk.axes) for _order, kernel, walk in walks]
  assert ("MMKNKN", [("Mi", 8), ("Ko", 2), ("No", 2), ("Ki", 1), ("Ni", 5)]) not in axes
  assert ("MKN", [("Mi", 8), ("Ki", 2), ("No", 2), ("Ni", 5)]) in axes


def test_an_include_leaving_out_a_derived_parameter_matches_the_ranked_kernel():
  from tensilelite.Components.LoopModel.Auto.report import AutoResult, Ranked
  from tensilelite.Utilities.loopmodel_autoselect import expand, resolveInclude

  free = ("WmmaFactorK", "VgprAllocA")
  derived = lambda state: dict(state, WmmaFactorK=1)
  tuned = resolveInclude({"WmmaFactorK": -1}, free, {"VgprAllocA": 3}, derived)
  assert tuned == {"WmmaFactorK": 1, "VgprAllocA": 3}
  # Refused by Solution, a group is kept as given.
  assert resolveInclude({}, free, {"VgprAllocA": 3}, lambda _state: None) == {"VgprAllocA": 3}

  config = {"BenchmarkProblems": [[{}, {"ForkParameters": [{"VgprAllocA": [-1]}]}]]}
  ranked = [Ranked({"WmmaFactorK": 1, "VgprAllocA": va}, 1297.0) for va in (4, 3)]
  out = expand(config, [({}, free, AutoResult(ranked[0], ranked=ranked))], include=[tuned])
  groups = out["BenchmarkProblems"][0][1]["ForkParameters"][-1]["Groups"][0]
  assert groups == [{"VgprAllocA": [4], "WmmaFactorK": [1]}, {"VgprAllocA": [3], "WmmaFactorK": [1]}]


def test_the_tuned_kernel_is_counted_at_or_below_its_emitted_vgprs(tuned):
  ev = evaluate.exact(tuned, _TUNED_ORDER, _TUNED, hw.GFX1250, _asm_caps())
  assert ev.feasible, ev.reason
  # The rings as the writer sizes them: MXSB's unit is 5 VGPRs, not its 10-VGPR K-step.
  assert ev.gpr.operands == {"A": 192, "B": 160, "MXSA": 12, "MXSB": 5}
  # A+B already hold the tail loop's 128 + 160 slabs.
  assert ev.gpr.tailReserve == 0
  assert ev.gpr.accumulator == 640
  # Under StinkyTofu allocation the B ring's top in the writer's layout, 3 below the emitted
  # 1023: the scale region's 12 + 5 aligned to 20, and the 6 addresses below A and 2-VGPR pad
  # before B.
  assert ev.gpr.scaleAlignment == 3
  assert ev.gpr.fixedVgpr == 6 + 2
  assert ev.gpr.vgpr == 1020
  # One more A buffer is over even as a lower bound.
  wider = space.RegisterChoice(space.SideChoice(2, 0, 1, 4), _TUNED.b)
  over = evaluate.exact(tuned, _TUNED_ORDER, wider, hw.GFX1250, _asm_caps())
  assert over.stage == "budget" and over.gpr.vgpr > 1024
  # WmmaFactorN=1 holds every B tile: the real kernel needs 1193 VGPRs and is refused.
  single = dataclasses.replace(_TUNED_ORDER, factorN=1)
  over = evaluate.exact(tuned, single, _TUNED, hw.GFX1250, _asm_caps())
  assert over.stage == "budget" and over.gpr.vgpr == 1184


def test_tier0_reserves_what_the_tail_slabs_outgrow_the_rings_by(tuned):
  kernel, walk = _walk(tuned)
  cWmma, cLds, rho, _loads = perf.orderCore(kernel, walk, hw.GFX1250)
  # A's 8 tiles and B's 10, 16 VGPRs each.
  assert perf.tailSlabs(kernel) == 128 + 160
  single = space.SideChoice(0, 0, 1, 1)
  for b, reserve in ((_TUNED.b, 0), (single, 16)):
    costA = perf.sideCost(kernel, walk, "A", _TUNED.a, hw.GFX1250, rho, True)
    costB = perf.sideCost(kernel, walk, "B", b, hw.GFX1250, rho, True)
    assert (costA.ring, costB.ring) == ((192, 160) if b == _TUNED.b else (192, 80))
    assert max(0, perf.tailSlabs(kernel) - costA.ring - costB.ring) == reserve
    ev = evaluate.exact(tuned, _TUNED_ORDER, space.RegisterChoice(_TUNED.a, b), hw.GFX1250,
                        _asm_caps())
    assert ev.gpr.tailReserve == reserve
  # Tier 0 counts the reserve into the pair's VGPRs.
  pinned = dict(tuned, **_TUNED.params(), **_TUNED_ORDER.params())
  pinned["PrefetchLocalReadB"], pinned["VgprAllocB"] = 0, 1
  (t, *_), _rejected, _examples = search._tier0(pinned, set(), hw.GFX1250, hw.GFX1250.maxVgpr)
  ringA = perf.sideCost(kernel, walk, "A", _TUNED.a, hw.GFX1250, rho, True)
  ringB = perf.sideCost(kernel, walk, "B", single, hw.GFX1250, rho, True)
  # Plus the pad before B and MXSA 12 + MXSB 5 aligned to 20.
  assert t.vgpr == ringA.regs + ringB.regs + 16 + 2 + 3


def test_with_the_target_tier0_counts_the_scale_rings_theta_sizes(tuned):
  pinned = dict(tuned, **_TUNED.params(), **_TUNED_ORDER.params())
  budget = hw.GFX1250.maxVgpr
  (estimated, *_), _rejected, _examples = search._tier0(pinned, set(), hw.GFX1250, budget)
  (exact, *_), _rejected, _examples = search._tier0(pinned, set(), hw.GFX1250, budget,
                                                    asmCaps=_asm_caps())
  # One VGPR per tile per buffer is 4 x 3 for MXSA and 5 x 2 for MXSB; θ's MXSB follows the
  # tiles B's ring covers, which one 5-VGPR unit spans.
  # Each aligned as the writer lays the scales out (24 and 20), with the pad before B.
  assert estimated.vgpr == 192 + 160 + 24 + 2
  assert exact.vgpr == 192 + 160 + 20 + 2
  # Over the free register choices, every kept candidate is counted as θ counts it.
  ranked, _rejected, _examples = search._tier0(tuned, set(space.SIDE_REGISTER_PARAMS),
                                               hw.GFX1250, budget, asmCaps=_asm_caps())
  assert ranked
  for t in ranked:
    ev = evaluate.exact(tuned, t.order, t.registers, hw.GFX1250, _asm_caps())
    assert t.vgpr + resources.fixedVgpr(tuned, hw.GFX1250) + ev.gpr.accumulator == ev.gpr.vgpr, \
        t.registers


def test_without_vgpr_allocation_the_writer_blocks_outside_the_rings_are_counted(tuned):
  state = dict(tuned, StinkyTofuRegisterAllocation=0)
  ev = evaluate.exact(state, _TUNED_ORDER, _TUNED, hw.GFX1250, _asm_caps())
  assert resources.nonRingVgprs(ev.kernel, hw.GFX1250, ev.gpr.operands) == {
      "Serial": 1, "BankPadB": 2, "GL2PrefetchAddr": 4,
      "LocalReadAddrA": 2, "LocalReadAddrB": 2, "LocalReadAddrMXSA": 1, "LocalReadAddrMXSB": 1,
      "SwapAddrA": 1, "SwapAddrB": 1, "SwapAddrMXSA": 1, "SwapAddrMXSB": 1}
  # Nothing is folded into the rings, so the tuned kernel no longer fits.
  assert ev.gpr.fixedVgpr == 17 and ev.gpr.vgpr == 1029
  assert ev.stage == "budget"


def test_a_search_with_nothing_free_returns_the_stated_kernel(tuned):
  result = search.search(tuned, set(), _asm_caps())
  assert result.winner is not None
  stated = dict(_TUNED_ORDER.params(), **_TUNED.params())
  assert {name: result.winner.params[name] for name in stated} == stated


def test_the_search_is_deterministic(tuned):
  first = search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps())
  second = search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps())
  assert first.ranked
  assert [r.params for r in first.ranked] == [r.params for r in second.ranked]
  assert all(r.vgpr <= hw.GFX1250.maxVgpr for r in first.ranked)


def test_the_free_search_ranks_the_tuned_kernel_with_the_best(default_search):
  result = default_search
  stated = dict(_TUNED_ORDER.params(), **_TUNED.params())
  places = [at for at, ranked in enumerate(result.ranked)
            if all(ranked.params[name] == value for name, value in stated.items())]
  # VGPRs are not ranked, so a pair equal on every ranked term may come first.
  assert places and places[0] < 2
  assert result.ranked[places[0]].key() == result.winner.key()


def test_a_search_for_the_winner_alone_picks_the_same_winner(tuned, default_search):
  alone = search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps(), topK=1)
  assert alone.winner.params == default_search.winner.params
  assert len(alone.ranked) == 1


def test_a_candidate_accept_refuses_gives_its_place_to_the_next(tuned, default_search):
  refused = default_search.ranked[0].params
  result = search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps(), topK=2,
                         accept=lambda params: "emit" if params == refused else None)
  assert result.rejected["emit"] == 1
  assert [r.params for r in result.ranked[:2]] == [r.params for r in default_search.ranked[1:3]]


def _order_choice(params):
  return (params["WmmaInnerOrder"], params["WmmaOuterOrder"], params["WmmaFactorM"],
          params["WmmaFactorN"], params["WmmaFactorK"])


def test_a_search_refused_everywhere_judges_every_candidate(tuned, all_candidates):
  judged = []
  result = search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps(),
                         accept=lambda params: judged.append(params) or "emit")
  assert not result.ranked and result.winner is None
  # No cap on attempts, and a refusal takes no order choice's place: every candidate is judged.
  assert len(judged) == result.rejected["emit"] == len(all_candidates.ranked) > 48
  assert max(Counter(_order_choice(p) for p in judged).values()) > search.PER_ORDER_CHOICE


def test_a_refused_candidate_leaves_its_order_choice_its_places(tuned, all_candidates):
  choice = _order_choice(all_candidates.ranked[0].params)
  ofChoice = [r.params for r in all_candidates.ranked if _order_choice(r.params) == choice]
  assert len(ofChoice) > search.PER_ORDER_CHOICE + 1
  refused = ofChoice[0]
  result = search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps(), band=float("inf"),
                         accept=lambda params: "build" if params == refused else None)
  kept = [r.params for r in result.ranked if _order_choice(r.params) == choice]
  assert kept == ofChoice[1:1 + search.PER_ORDER_CHOICE]


def test_tier0_drops_choices_over_the_copies_cap(tuned, tier0_uncapped):
  budget = hw.GFX1250.maxVgpr - resources.fixedVgpr(tuned, hw.GFX1250) - 640
  assert max(t.copies for t in tier0_uncapped) > search.MAX_COPIES
  capped, _rejected, _examples = search._tier0(tuned, _SEARCHED_FREE, hw.GFX1250, budget,
                                               asmCaps=_asm_caps())
  assert capped and max(t.copies for t in capped) <= search.MAX_COPIES
  # An order keeps its best under the cap, so what the cap does not drop stays.
  assert set(t for t in tier0_uncapped if t.copies <= search.MAX_COPIES) <= set(capped)


def test_tier0_scores_no_side_choice_over_the_copies_cap(tuned):
  # Skipped before its cost: the choices scored under the cap are the uncapped ones within it.
  kernel, walk = _walk(tuned)
  _cWmma, _cLds, rho, _dsLoads = perf.orderCore(kernel, walk, hw.GFX1250)
  for side in ("A", "B"):
    def valid(maxCopies):
      return search._validChoices(kernel, walk, side, _SEARCHED_FREE, tuned, hw.GFX1250, rho, True,
                                  hw.GFX1250.maxVgpr, maxCopies=maxCopies)
    uncapped = valid(None)
    assert max(cost.copies for cost, _choice in uncapped) > search.MAX_COPIES
    assert valid(search.MAX_COPIES) == [(cost, choice) for cost, choice in uncapped
                                        if cost.copies <= search.MAX_COPIES]


def test_tier0_counts_the_steady_body_copies_theta_unrolls(tuned, tier0_uncapped):
  from tensilelite.LoopModel.quantities import ring_trip_copies
  # A and B from the walk's units per trip, the MX scale rings from θ.
  for t in tier0_uncapped[:400]:
    ev = evaluate.exact(tuned, t.order, t.registers, hw.GFX1250, _asm_caps())
    assert t.copies == ring_trip_copies(ev.theta, ev.S), (t.order, t.registers)
  assert len({t.copies for t in tier0_uncapped[:400]}) > 5


def test_a_writer_exception_refuses_the_candidate_at_emit(monkeypatch):
  from config_harness import solutions_from_config
  from toolchain_test_helpers import toolchain_for
  from tensilelite.Components.LoopModel.Auto import expand
  from tensilelite.create_library import run

  def raises(*_args, **_kwargs):
    raise ValueError("a θ the writer cannot build")

  solution, = solutions_from_config(_CONFIG, arch=_ARCH)
  monkeypatch.setattr(run, "processKernelSource", raises)
  body, reason = expand.emittedLoop(solution, toolchain_for(_ARCH)[0])
  assert body is None
  assert reason == "the kernel writer raised ValueError: a θ the writer cannot build"


def test_the_writer_counts_the_vgprs_outside_the_rings():
  from config_harness import solutions_from_config
  from tensilelite.Components.LoopModel.Auto import expand

  solution, = solutions_from_config(_CONFIG, arch=_ARCH)
  # Under StinkyTofu allocation: the 6 addresses between the accumulator and A, as the model
  # counts them (the pad before B and the scale region follow the candidate's rings).
  assert resources.writerFixedVgpr(solution) == 6
  state = expand.probeState(solution)
  assert state[resources.WRITER_FIXED] == 6 == resources.fixedVgpr(state, hw.GFX1250)
  # Without it, also what the writer lays out above the rings: Serial, the 4 GL2 prefetch
  # and the 4 swap addresses.
  solution._state["StinkyTofuRegisterAllocation"] = 0
  assert resources.writerFixedVgpr(solution) == 6 + 9


def test_the_writer_s_vgprs_outside_the_rings_do_not_move_with_the_searched_parameters(tuned):
  import random
  from config_harness import solutions_from_config
  from toolchain_test_helpers import toolchain_for
  from tensilelite.BenchmarkProblems import _build_and_validate_solution
  from tensilelite.Common.Types import makeDebugConfig
  from tensilelite.Components.LoopModel.Auto import expand

  solution, = solutions_from_config(_CONFIG, arch=_ARCH)
  start = resources.writerFixedVgpr(solution)
  assembler, isaInfoMap = toolchain_for(_ARCH)
  free = set(space.ORDER_PARAMS) | set(space.SIDE_REGISTER_PARAMS)
  ranked, _rejected, _examples = search._tier0(tuned, free, hw.GFX1250, hw.GFX1250.maxVgpr,
                                               asmCaps=_asm_caps())
  orders = {}
  for t in ranked:
    orders.setdefault(t.order, t)
  sample = list(orders.values())[:12] + random.Random(3).sample(ranked, 12)
  for t in sample:
    state = dict(tuned, **t.order.params(), **t.registers.params())
    state[expand.KEY] = 0
    built = _build_and_validate_solution(state, assembler, makeDebugConfig({}), isaInfoMap,
                                         silent=True)
    if built is not None:
      assert resources.writerFixedVgpr(built) == start, (t.order, t.registers)


def test_an_emit_that_aborts_the_process_refuses_the_candidate(monkeypatch):
  import os
  from tensilelite.Components.LoopModel.Auto import expand

  monkeypatch.setattr(expand, "emittedLoop", lambda solution, assembler: (["s_nop 0"], None))
  assert expand.emitsApart(None, None) == (True, None)
  # As a StinkyTofu UNREACHABLE does: the child dies, and the build goes on.
  monkeypatch.setattr(expand, "emittedLoop", lambda solution, assembler: os.abort())
  assert expand.emitsApart(None, None) == (False, "the emit died of SIGABRT")

  def raises(solution, assembler):
    raise RuntimeError("no θ")

  monkeypatch.setattr(expand, "emittedLoop", raises)
  assert expand.emitsApart(None, None) == (False, "the emit raised RuntimeError: no θ")


def test_a_free_split_cuts_only_the_strided_axis():
  # K contiguous (TN): split the macro tile; M/N contiguous: split DepthU.
  unrollMajor = {"ProblemType": {"TLUA": False, "TLUB": False}}
  tlu = {"ProblemType": {"TLUA": True, "TLUB": True}}
  for name in space.SPLIT_PARAMS:
    assert search.splitDomain(unrollMajor, name) == (0, 1)
    assert search.splitDomain(tlu, name) == (0, 2)
  pairs = search.splitPairs(dict(unrollMajor, TDMSplitB=2), {"TDMSplitA"})
  assert pairs == [{"TDMSplitA": 0, "TDMSplitB": 2}, {"TDMSplitA": 1, "TDMSplitB": 2}]


def test_the_splits_are_free_unless_stated():
  from tensilelite.Common.GlobalParameters import defaultSolution
  splits = set(space.SPLIT_PARAMS)
  assert splits <= set(space.freeParams(defaultSolution))
  assert not splits & set(space.freeParams(dict(defaultSolution, TDMSplitA=0, TDMSplitB=0)))
  # The shorthand states both: Solution refuses it beside any other nonzero split.
  assert not splits & set(space.freeParams(dict(defaultSolution, TDMSplit=True)))


def test_each_storage_region_is_one_tensor_load_per_trip(tuned):
  # The MX scales ride A's and B's descriptors (TDMFuse), so they add no load of their own.
  counts = {}
  for split in ((0, 0), (1, 0), (0, 1), (1, 1)):
    kernel = dict(tuned, TDMSplitA=split[0], TDMSplitB=split[1])
    counts[split] = perf.tensorLoads(kernel)
  assert counts == {(0, 0): 2, (1, 0): 3, (0, 1): 3, (1, 1): 4}


def test_tier0_charges_every_tensor_load_of_the_trip(tuned):
  budget = hw.GFX1250.maxVgpr
  costs = hw.GFX1250
  free = dataclasses.replace(costs, tdmIssueCycles=0, tdmBarrierCycles=0)
  (priced, *_), _rejected, _examples = search._tier0(tuned, set(), costs, budget)
  (bare, *_), _rejected, _examples = search._tier0(tuned, set(), free, budget)
  # Each load's issue, and the barriers of each load per wave beyond the first.
  assert priced.overlap - bare.overlap == 2 * costs.tdmIssueCycles + costs.tdmBarrierCycles


def test_each_extra_tensor_load_brings_its_barriers_to_the_trip_bound(tuned):
  costs = hw.GFX1250
  bounds = {}
  for split in ((0, 0), (1, 0), (1, 1)):
    kernel, reason = evaluate.applyOrder(dict(tuned, TDMSplitA=split[0], TDMSplitB=split[1]),
                                         _TUNED_ORDER)
    assert kernel is not None, reason
    bounds[split] = perf.tdmTripBound(kernel, costs)
  # 1267 cycles of landing, the trip's barrier chain, and the barriers of each load per wave past
  # the first: two loads unsplit, three and four split along M/N.  The MT splits move no more.
  assert bounds[(0, 0)] == pytest.approx(1267.2 + costs.tdmTripSync + costs.tdmBarrierCycles)
  assert bounds[(1, 0)] - bounds[(0, 0)] == pytest.approx(costs.tdmBarrierCycles)
  assert bounds[(1, 1)] - bounds[(0, 0)] == pytest.approx(2 * costs.tdmBarrierCycles)


def test_a_split_side_has_one_window_per_region(tuned):
  unsplit, _reason = evaluate.applyOrder(tuned, _TUNED_ORDER)
  split, _reason = evaluate.applyOrder(dict(tuned, TDMSplitA=1), _TUNED_ORDER)
  walks = {name: perf.NestWalk(kernel, space.registerShapes(kernel))
           for name, kernel in (("unsplit", unsplit), ("split", split))}
  assert walks["unsplit"].tdmWindows("A", 1, 2, 3, 2) == [(-260, -80)]
  # Mo is A's storage region: its four units alternate between the two halves.
  assert walks["split"].unitRegions("A", 1) == [0, 1, 0, 1]
  # Each half's load waits only for its own half: region 0's last read is earlier, region 1's
  # first read later, so each has 240 WMMAs where the side as a whole has 180.
  assert walks["split"].tdmWindows("A", 1, 2, 3, 2) == [(-320, -80), (-260, -20)]
  assert walks["split"].tdmWindow("A", 1, 2, 3, 2) == (-260, -80)
  # The first region to issue has landed after half the transfer.
  cWmma, cLds, rho, _loads = perf.orderCore(split, walks["split"], hw.GFX1250)
  cost = perf.sideCost(split, walks["split"], "A", _TUNED.a, hw.GFX1250, rho, True)
  assert cost.windows == ((-320, -80, 127, 0.5), (-260, -20, 127, 1.0))
  assert cost.tdm == (-260, -80, 127)
  # Unsplit, the one region is the side's window with all of the landing.
  cWmma, cLds, rho, _loads = perf.orderCore(unsplit, walks["unsplit"], hw.GFX1250)
  cost = perf.sideCost(unsplit, walks["unsplit"], "A", _TUNED.a, hw.GFX1250, rho, True)
  assert cost.windows == (cost.tdm + (1.0,),)


def test_a_region_lands_after_its_share_of_the_transfer():
  latency, perPosition = 800.0, 8.0
  # Needed 40 positions (320 cycles) after it may issue: all of the landing waits 480, half 80.
  assert perf.tdmWindowExposed([(0, 40, 0, 1.0)], latency, perPosition) == 480
  assert perf.tdmWindowExposed([(0, 40, 0, 0.5)], latency, perPosition) == 80


def test_tier0_exposes_the_tensor_load_latency_of_a_one_copy_body(tuned):
  budget = hw.GFX1250.maxVgpr
  free = set(space.SIDE_REGISTER_PARAMS)
  # The cluster handshakes also favour the longer body (`test_cluster_handshakes_...`); left
  # out, the tensor-load latency is the one difference.
  costs = dataclasses.replace(hw.GFX1250, clusterHandshakeCycles=0)
  ranked, _rejected, _examples = search._tier0(tuned, free, costs, budget, keep=None)
  hidden, _rejected, _examples = search._tier0(
      tuned, free, dataclasses.replace(costs, tdmLatency=0), budget, keep=None)
  overlaps = {t.registers: t.overlap for t in ranked}
  both = [t for t in hidden if t.registers in overlaps]
  assert {t.copies == 1 for t in both} == {True, False}
  # A longer body's trip (at least the 1497-cycle trip bound) covers the latency; a one-copy
  # body drains it.
  for t in both:
    assert overlaps[t.registers] - t.overlap == (costs.tdmLatency if t.copies == 1 else 0)
  # Without the latency a one-copy body ties the best.
  assert min(t.overlap for t in hidden if t.copies == 1) == hidden[0].overlap
  assert ranked[0].registers == _TUNED


def test_cluster_handshakes_follow_rule3_and_the_reduced_cadence(tuned, monkeypatch):
  from tensilelite.Common.GlobalParameters import globalParameters
  import dataclasses
  kernel, walk = _walk(tuned)
  cWmma, cLds, _rho, dsLoads = perf.orderCore(kernel, walk, hw.GFX1250)
  trip = max(cWmma, cLds)
  assert kernel["ClusterBarrier"] and perf.tensorLoads(kernel) == 2
  # By default the reduced cadence is charged as Rule 3's: no body earns fewer handshakes.
  for copies in (1, 3, 117):
    assert perf.clusterHandshakes(kernel, hw.GFX1250, cWmma, dsLoads, copies, trip) == 2
  costs = dataclasses.replace(hw.GFX1250, creditReducedHandshakes=True)
  # Credited: one copy holds 1280 WMMA cycles, under the 2500 the reduced cadence needs: a handshake for
  # each of the trip's 2 tensor loads.  Three copies hold 3840: one per 2000 cycles, 0.64 a trip.
  assert perf.clusterHandshakes(kernel, costs, cWmma, dsLoads, 1, trip) == 2
  assert perf.clusterHandshakes(kernel, costs, cWmma, dsLoads, 3, trip) == pytest.approx(0.64)
  # The rate, not the body's rounded count: more copies buy nothing past the threshold.
  assert perf.clusterHandshakes(kernel, costs, cWmma, dsLoads, 117, trip) == pytest.approx(0.64)
  # The module option overrides the heuristic either way.
  monkeypatch.setitem(globalParameters, "StinkyTofuModuleOptions", {"ReduceClusterBarrierPerLoop": 0})
  assert perf.clusterHandshakes(kernel, costs, cWmma, dsLoads, 3, trip) == 2
  monkeypatch.setitem(globalParameters, "StinkyTofuModuleOptions", {"ReduceClusterBarrierPerLoop": 1})
  assert perf.clusterHandshakes(kernel, costs, cWmma, dsLoads, 1, trip) == 1
  # No cluster, no handshake.
  assert perf.clusterHandshakes(dict(kernel, ClusterBarrier=False), costs, cWmma, dsLoads, 1, trip) == 0


def test_a_trip_is_no_shorter_than_the_chips_memory_delivers_its_tiles(tuned):
  kernel, _walk_ = _walk(tuned)
  costs = hw.GFX1250
  stream = perf.memoryTripCycles(kernel, costs)
  # Each MXF8 tile, its scales with it, is loaded once per trip.  On the full square grid (one
  # workgroup per CU, 16 x 16 macro tiles) 16 workgroups ask for each tile: the cache delivers
  # every one, DRAM streams only the 16 + 16 that differ.
  unicast = dict(kernel, Multicast=False)
  tiles = (256 + 320) * 256 * (1 + 1 / 32)
  assert perf.memoryTripCycles(unicast, costs) == \
      pytest.approx(tiles * costs.cuCount / costs.l2BytesPerCycle)
  assert tiles * costs.cuCount / costs.l2BytesPerCycle > tiles * 16 / costs.dramBytesPerCycle
  # Under a slower DRAM the distinct tiles are the trip.
  slow = dataclasses.replace(costs, dramBytesPerCycle=costs.l2BytesPerCycle / 64)
  assert perf.memoryTripCycles(unicast, slow) == pytest.approx(tiles * 16 / slow.dramBytesPerCycle)
  # Multicast merges the cluster's requests for one tile, at most multicastMergeMax to a return.
  if kernel.get("Multicast") and list(kernel["ClusterDim"]) == [4, 4]:
    assert stream == pytest.approx(perf.memoryTripCycles(unicast, costs) / 4)
  for asking, merged in ((1, 1), (2, 2), (4, 4), (5, 5), (8, 4), (16, 4)):
    cluster = dict(kernel, Multicast=True, ClusterDim=[asking, asking])
    assert perf.multicastMerge(cluster, costs, "A") == pytest.approx(merged)
  assert perf.multicastMerge(unicast, costs, "A") == 1
  # A set drained every trip idles the stream through the barrier chain; split in two, half shows.
  assert perf.memoryTripBound(kernel, costs) == pytest.approx(stream + costs.tdmTripSync)
  assert perf.memoryTripBound(dict(kernel, TDMSplitB=1), costs) == \
      pytest.approx(stream + costs.tdmTripSync / 2)


def test_under_a_memory_bound_the_split_twin_ranks_ahead(tuned):
  # Unicast, the full grid is memory-bound: both twins wait on the stream, and the split one
  # idles less.  On a chip whose memory keeps up the split's extra load makes it the slower one.
  costs = hw.GFX1250
  fast = dataclasses.replace(costs, l2BytesPerCycle=1e12, dramBytesPerCycle=1e12, tdmTripSync=0)
  pinned = dict(tuned, Multicast=False, **_TUNED.params(), **_TUNED_ORDER.params())

  def score(state, costs):
    (t, *_), _rejected, _examples = search._tier0(state, set(), costs, costs.maxVgpr)
    return t.score
  split = dict(pinned, TDMSplitB=1)
  assert score(split, fast) > score(pinned, fast)
  assert score(split, costs) < score(pinned, costs)
  assert score(pinned, costs) == pytest.approx(perf.memoryTripBound(_walk(pinned)[0], costs))


def test_an_mx_scale_set_of_its_own_is_a_tensor_load(tuned):
  # The tuned kernel's scales ride A's and B's descriptors (TDMFuse 1, `paired`).  Under TDMFuse 0
  # (`MX_AB`) A and B share one descriptor and the scales another, which the TDM loads because A
  # and B are: 2 loads, though no enableTDMMXS* is set.
  kernel, _walk_ = _walk(tuned)
  assert perf.tensorLoads(kernel) == 2
  assert all(not kernel.get("enableTDM" + tc) for tc in ("MXSA", "MXSB"))
  assert perf.tensorLoads(dict(kernel, TDMFuse=0)) == 2


def test_the_tensor_load_window_runs_from_the_buffer_free_to_the_first_read(tuned):
  kernel, walk = _walk(tuned)
  assert perf.ldsDepth(kernel, "A") == perf.ldsDepth(kernel, "B") == 2
  # Chunk c overwrites chunk c-2.  From the start of c's trip: A's last read of c-2 is 260
  # WMMAs earlier, and PLR 2 reads c's first unit 80 WMMAs early.  B (PLR 1): 240 and 40.
  assert walk.tdmWindow("A", 1, 2, 3, 2) == (-260, -80)
  assert walk.tdmWindow("B", 1, 1, 2, 2) == (-240, -40)
  # PLR moves the buffer's last read and the chunk's first read alike: 220 WMMAs at any
  # depth.  PLR 2 in a three-buffer ring is shorter, its refills held for their slots.
  assert [walk.tdmWindow("A", 1, plr, None, 2) for plr in (0, 4, 8)] == [
      (-220, 0), (-380, -160), (-540, -320)]
  # A third buffer adds a trip.
  assert walk.tdmWindow("A", 1, 2, 3, 3) == (-420, -80)
  # A ring too short to be correct has no window either.
  assert walk.tdmWindow("A", 1, 0, 1, 2) is None


def test_tensor_loads_short_of_their_window_wait_in_order():
  latency, perPosition = 800.0, 8.0
  assert perf.tdmWindowExposed([None], latency, perPosition) == 0.0
  # The load issues once the buffer's last read has returned.
  assert perf.tdmWindowExposed([(0, 100, 0)], latency, perPosition) == 0.0
  assert perf.tdmWindowExposed([(0, 100, 300)], latency, perPosition) == 300
  # B's load lands during A's wait, so only A's shortfall shows.
  assert perf.tdmWindowExposed([(0, 32, 0), (10, 48, 0)], latency, perPosition) == \
      latency - 32 * 8
  # Issued after A's wait, B's load waits its own shortfall too.
  assert perf.tdmWindowExposed([(0, 32, 0), (40, 48, 0)], latency, perPosition) == \
      2 * latency - 40 * 8


def test_tier0_charges_a_tensor_load_the_window_cannot_cover(tuned):
  kernel, walk = _walk(tuned)
  cWmma, cLds, rho, _loads = perf.orderCore(kernel, walk, hw.GFX1250)
  perPosition = max(cWmma, cLds) / walk.wmmas
  windows = [perf.sideCost(kernel, walk, side, choice, hw.GFX1250, rho, True).tdm
             for side, choice in (("A", _TUNED.a), ("B", _TUNED.b))]
  # The read return is the last unit's ds_load_b128 drain past the barrier: A's 16 loads
  # 56 + 15 x 4 + 11, B's 20 loads 4 more.
  assert windows == [(-260, -80, 127), (-240, -40, 135)]
  # 256 + 320 rows land in 1267 cycles.
  landing = perf.tdmLandingLatency(kernel, hw.GFX1250)
  assert landing == pytest.approx(1267.2)
  # A's window, 180 WMMAs (1440 cycles) less its read return, covers it by 46.
  assert perf.tdmExposed(cWmma, cLds, 3, hw.GFX1250, windows, perPosition, landing) == 0.0
  # Landing in 1500, A's load is 187 short; B's lands within A's wait.
  assert perf.tdmExposed(cWmma, cLds, 3, hw.GFX1250, windows, perPosition, 1500) == 187


def test_tensor_loads_walk_rows_of_the_contiguous_axis(tuned):
  kernel, _walk_ = _walk(tuned)
  # TN, K contiguous: one row per M or N index, 256 bytes long.
  rows, payload, splitBytes = perf.tdmTransfer(kernel)
  assert rows == 256 + 320
  assert payload == (256 + 320) * 256
  assert splitBytes == 0
  # The rows take longer (1267) than the bytes (1229).
  assert perf.tdmLandingLatency(kernel, hw.GFX1250) == pytest.approx(1267.2)
  assert payload / hw.GFX1250.tdmBytesPerCycle == pytest.approx(1228.8)
  # A DU split cuts the contiguous K: A's half-rows load region by region, about another pass
  # over A's bytes on top of the unsplit landing.
  split = dict(kernel, TDMSplitA=2)
  assert perf.tdmTransfer(split) == (rows, payload, 256 * 256)
  assert perf.tdmLandingLatency(split, hw.GFX1250) == pytest.approx(
      1267.2 + 256 * 256 / hw.GFX1250.tdmSplitBytesPerCycle)
  # An MT split cuts the strided axis: nothing more to move.
  assert perf.tdmTransfer(dict(kernel, TDMSplitA=1)) == (rows, payload, 0)


def test_a_transposed_operand_walks_depthu_rows(tuned):
  kernel, _walk_ = _walk(tuned)
  pt = dict(kernel["ProblemType"], TLUA=True, TLUB=True)
  nt = dict(kernel, ProblemType=pt)
  # M and N contiguous: 256 K rows each, 256 and 320 bytes long.
  assert perf.tdmTransfer(nt) == (2 * 256, (256 + 320) * 256, 0)
  # Now the MT split cuts the contiguous axis and the DU split does not.
  assert perf.tdmTransfer(dict(nt, TDMSplitB=1)) == (2 * 256, (256 + 320) * 256, 320 * 256)
  assert perf.tdmTransfer(dict(nt, TDMSplitB=2)) == perf.tdmTransfer(nt)


def test_tier0_trip_is_no_shorter_than_its_tensor_loads_land(tuned, monkeypatch):
  budget = hw.GFX1250.maxVgpr
  # With the reduced cadence credited, the tuned kernel's overlap is under its landing.
  costs = dataclasses.replace(hw.GFX1250, creditReducedHandshakes=True)
  sync = costs.tdmTripSync + costs.tdmBarrierCycles
  (fast, *_), _rejected, _examples = search._tier0(tuned, set(), costs, budget)
  # The two loads per wave land in 1267 and the trip waits its barriers on top: 1497.
  assert fast.score == pytest.approx(1267.2 + sync)
  # A trip the bound sets stretches its windows too: they cover the landing, so the window
  # adds nothing to the overlap.
  slow = dataclasses.replace(costs, tdmRowCycles=10.0)
  (stretched, *_), _rejected, _examples = search._tier0(tuned, set(), slow, budget)
  assert stretched.score == pytest.approx(10.0 * (256 + 320) + sync)
  assert stretched.overlap == fast.overlap
  # Without the latency terms the overlap is the WMMA core, both loads' issue, the second load's
  # barriers and the trip overhead: 1467, under the bound...
  monkeypatch.setattr(perf, "tdmExposed", lambda *args, **kwargs: 0.0)
  (base, *_), _rejected, _examples = search._tier0(tuned, set(), costs, budget)
  # ...with the reduced cadence's cluster handshakes, 1280 / 2000 a trip.
  handshakes = 1280 / 2000 * costs.clusterHandshakeCycles
  assert base.overlap == pytest.approx(fast.overlap)
  assert base.overlap == pytest.approx(1280 + 2 * 40 + 90 + handshakes + 17)
  assert base.score == fast.score
  # ...and a longer landing raises the bound with it.
  (bound, *_), _rejected, _examples = search._tier0(tuned, set(), slow, budget)
  assert bound.score == pytest.approx(10.0 * (256 + 320) + sync)
  assert bound.overlap == base.overlap
  # The trips the bound ties still rank on their overlap.
  tied, _rejected, _examples = search._tier0(tuned, {"PrefetchLocalReadA", "VgprAllocA"}, slow,
                                             budget, None)
  overlaps = [c.overlap for c in tied if c.score == bound.score]
  assert len(set(overlaps)) > 1 and overlaps == sorted(overlaps)


def test_the_ds_read_return_drains_like_stinkytofu():
  costs = hw.GFX1250
  # Up to the queue depth each load ahead costs a wave's issue slot.
  assert perf.drainLatency(costs, 56, 16, 4) == 56 + 15 * 4
  # Past it ds_load_b128 retires two a cycle, and its drain stops at 255.
  assert perf.drainLatency(costs, 56, 40, 4) == 56 + 15 * 4 + 24 * 4 // 2
  assert perf.drainLatency(costs, 56, 100, 4) == 255
  # ds_load_b64 retires four a cycle and stops at 131.
  assert perf.drainLatency(costs, 52, 40, 4, 8) == 131
  # Waves sharing the queue clamp to 1..4.
  assert perf.drainLatency(costs, 56, 16, 8) == perf.drainLatency(costs, 56, 16, 4)
  assert perf.drainLatency(costs, 56, 16, 0) == 56 + 15


def test_the_steady_loop_is_read_from_loop_begin_to_its_back_edge():
  from tensilelite.Components.LoopModel.Auto import expand

  body = ["ds_load_b128 v[0:3], v100", "s_wait_dscnt 0x0",
          "v_wmma_f32_16x16x128 v[8:15], v[0:15], v[16:31], v[8:15]",
          "s_cbranch_scc0 label_LoopBeginL"]
  source = "x:\nlabel_LoopBeginL:\n  " + "\n  ".join(body) + "  // back edge\nlabel_End:\n"
  assert expand.loopBody(source) == body
  assert expand.loopBody("x:\n  s_endpgm\n") is None


def _free_config(tmp_path, autoSelect):
  from tensilelite import LibraryIO
  import yaml

  config = LibraryIO.read(_CONFIG)
  forks = config["BenchmarkProblems"][0][1]["ForkParameters"]
  for entry in forks:
    for name in list(entry):
      if name in _SEARCHED_FREE:
        entry[name] = [-1]
  forks.append({"LoopModelAutoSelect": [autoSelect]})
  path = tmp_path / ("auto%d.yaml" % autoSelect)
  path.write_text(yaml.safe_dump(config, default_flow_style=None))
  return str(path)


def test_auto_select_states_its_choice_in_the_solution(auto_select_1):
  assert len(auto_select_1) == 1
  state = auto_select_1[0]
  assert state["LoopModelAutoSelect"] == 0
  for name in _SEARCHED_FREE:
    assert int(state[name]) != -1, name
  # Stated values: the no-load loop is dropped, as for a config that names them.
  assert state["SuppressNoLoadLoop"] is True


def test_auto_select_n_benchmarks_the_n_best_candidates(tmp_path, auto_select_1):
  states = _derive(_free_config(tmp_path, 3))
  assert len(states) == 3
  chosen = [tuple(int(state[name]) for name in sorted(_SEARCHED_FREE)) for state in states]
  assert len(set(chosen)) == 3
  for state in states:
    assert state["LoopModelAutoSelect"] == 0
    assert state["SuppressNoLoadLoop"] is True
  # N = 1 picks one kernel alone: tier 0's first that builds and emits.
  assert len(auto_select_1) == 1 and auto_select_1[0]["LoopModelAutoSelect"] == 0


def test_split_pairs_ranked_together_keep_the_same_candidates_with_fewer_emits(monkeypatch):
  from tensilelite.Components.LoopModel.Auto.report import AutoResult, Ranked

  pairs = [{"TDMSplitA": 0, "TDMSplitB": 0}, {"TDMSplitA": 0, "TDMSplitB": 1},
           {"TDMSplitA": 1, "TDMSplitB": 0}]
  # Each pair's tier 0 ranking: (order choice, score), best first.
  tier0 = {(0, 0): [("x", 100), ("x", 100), ("x", 105), ("y", 110), ("y", 130)],
           (0, 1): [("x", 100), ("y", 102), ("y", 104), ("x", 120)],
           (1, 0): [("y", 90), ("y", 101), ("x", 125)]}

  def scored(probe, free, asmCaps, **options):
    pair = (probe["TDMSplitA"], probe["TDMSplitB"])
    return AutoResult(None), [(order, Ranked({"id": 10 * pairs.index(dict(zip(space.SPLIT_PARAMS, pair))) + at}, score))
                              for at, (order, score) in enumerate(tier0[pair])]

  monkeypatch.setattr(search, "_scored", scored)
  monkeypatch.setattr(search, "splitPairs", lambda pristine, free: pairs)

  def ranked(topK, perPair):
    asked = []

    def accept(params):
      asked.append(params["id"])
      return "emit" if params["id"] == 1 else None      # pair 0's second does not emit

    result = search.rankSplits({}, set(space.SPLIT_PARAMS), lambda state: state, None, topK=topK,
                               accept=accept, perPair=perPair)
    return [(item.params["id"], item.params["TDMSplitA"], item.params["TDMSplitB"])
            for item in result.ranked], asked, result

  # Pair by pair, each pair is asked until 4 of its own are accepted: 12 candidates emitted.
  each, askedEach, _result = ranked(4, True)
  assert len(askedEach) == 12
  # Together, in tier 0's order over the pairs, until 4 are: 5 emitted, one of them refused.
  together, asked, result = ranked(4, False)
  assert asked == [20, 0, 1, 10, 21]
  assert together == [(20, 1, 0), (0, 0, 0), (10, 0, 1), (21, 1, 0)] == each[:4]
  assert result.rejected["emit"] == 1 and result.winner is result.ranked[0]
  # An order choice's two places are counted inside its pair, as pair by pair: pair 0's third
  # "x" comes in once its second was refused, pair 1's "y" pair is full after two.
  together, asked, _result = ranked(8, False)
  assert together == ranked(8, True)[0][:8]
  assert [item[0] for item in together] == [20, 0, 10, 21, 11, 12, 2, 3] and len(asked) == 9
  # A score band is a per-pair notion.
  with pytest.raises(ValueError, match="perPair"):
    search.rankSplits({}, set(space.SPLIT_PARAMS), lambda state: state, None, perPair=False,
                      band=0.1)


def test_candidates_judged_in_batches_are_ranked_as_judged_one_at_a_time():
  import random
  from tensilelite.Components.LoopModel.Auto.report import AutoResult, Ranked

  rng = random.Random(7)
  for trial in range(300):
    count = rng.randrange(0, 40)
    entries = []
    for at in range(count):
      item = Ranked({"id": at}, float(rng.randrange(5)))
      entries.append((item.key(), rng.randrange(3), at, rng.choice("xyz"), item))
    entries.sort(key=lambda entry: entry[:3])
    refused = {at for at in range(count) if rng.random() < 0.3}
    topK, perOrder = rng.randrange(1, 12), rng.choice((None, 1, 2, 3))
    emitCap = rng.choice((None, search.EMITS_PER_KEPT * topK, rng.randrange(1, 10)))

    # One at a time, as the search accepted them before it took batches.
    counts, expected, judgedOnce = {}, [], []
    for _key, pair, _position, order, item in entries:
      if len(expected) >= topK:
        break
      if emitCap is not None and len(judgedOnce) >= emitCap:
        break
      if perOrder is not None and counts.get((pair, order), 0) >= perOrder:
        continue
      judgedOnce.append(item.params["id"])
      if item.params["id"] in refused:
        continue
      counts[(pair, order)] = counts.get((pair, order), 0) + 1
      expected.append(item.params["id"])

    def run(batch, judged=None):
      merged = search.Merged(AutoResult(None), copy.deepcopy(entries), topK, perOrder, 0.0,
                             emitCap)
      asked, batches = [], []

      def accept(params):
        asked.append(params["id"])
        return "emit" if params["id"] in refused else None

      acceptance = search.acceptInOrder(merged, batch, judged)
      try:
        sent = next(acceptance)
        while True:
          batches.append(len(sent))
          sent = acceptance.send([accept(params) for params in sent])
      except StopIteration:
        pass
      result = merged.result
      return [item.params["id"] for item in result.ranked], dict(result.rejected), \
          result.examples, asked, batches

    ranked, rejected, examples, asked, _batches = run(1)
    assert ranked == expected and asked == judgedOnce, trial
    for batch in (None, 2, 5):
      other = run(batch)
      assert other[:3] == (ranked, rejected, examples), (trial, batch)
      # Exactly the candidates judged one at a time: none for nothing.
      assert sorted(other[3]) == sorted(asked), (trial, batch)
    # A cap under 2 N can take another batch: the walk counts candidates skipped at perOrder
    # for ones not judged yet towards it.
    if not refused & set(asked) and (emitCap is None or emitCap >= 2 * topK):
      assert len(run(None)[4]) <= 1, trial
    # Stages known beforehand are not asked for again and change nothing.
    known = {at: "emit" for at, entry in enumerate(entries)
             if entry[4].params["id"] in refused and rng.random() < 0.5}
    other = run(None, known)
    assert other[:3] == (ranked, rejected, examples), trial
    knownIds = {entries[at][4].params["id"] for at in known}
    assert sorted(other[3]) == sorted(at for at in asked if at not in knownIds), trial


def test_auto_select_keeps_tier_0_s_first_n_that_build_and_emit(monkeypatch):
  from tensilelite.Components.LoopModel.Auto import expand
  from tensilelite.Components.LoopModel.Auto.report import AutoResult, Ranked

  name = "PrefetchLocalReadA"
  values = (1, 3, 4, 5)

  def merged(pristine, free, deriveProbe, asmCaps, topK, **options):
    entries = [((1000.0,), 0, at, at, Ranked({name: value}, 1000.0))
               for at, value in enumerate(values)]
    return search.Merged(AutoResult(None), entries, topK, None, 0.0)

  class Built(dict):
    _state = {}

  monkeypatch.setattr(expand, "mergedSplits", merged)
  monkeypatch.setattr(expand.space, "freeParams", lambda state: (name,))
  pristine = {name: -1, "ISA": (12, 5, 0)}
  choices, result = expand.expandFork(pristine, 2, Built, None, emits=lambda solution: True)
  assert choices == [{name: 1}, {name: 3}] and result.winner is result.ranked[0]
  # The emit is the gate: without one for 1, the next takes its place.
  choices, result = expand.expandFork(pristine, 2, Built, None,
                                      emits=lambda solution: solution[name] != 1)
  assert choices == [{name: 3}, {name: 4}] and result.rejected["emit"] == 1
  # Solution's refusal is counted at its own stage.
  choices, result = expand.expandFork(pristine, 2, lambda state: None if state[name] == 3
                                      else Built(state), None, emits=lambda solution: True)
  assert choices == [{name: 1}, {name: 4}] and result.rejected["build"] == 1


def _two_pair_merged(topK, perOrder=None):
  from tensilelite.Components.LoopModel.Auto.report import AutoResult, Ranked
  # Pair 0's candidates are ids 0-4, pair 1's 10-14, interleaved in tier 0's order.
  entries = [((float(at),), at % 2, at // 2, "x", Ranked({"id": 10 * (at % 2) + at // 2},
                                                          float(at)))
             for at in range(10)]
  return search.Merged(AutoResult(None), entries, topK, perOrder, 0.0)


def test_an_sgpr_refusal_stops_judging_its_split_pair():
  for batch in (1, 2, None):
    merged = _two_pair_merged(topK=3)
    asked = []

    def accept(params):
      asked.append(params["id"])
      return search.SGPR_STAGE if params["id"] < 10 else None

    search.drive(search.acceptInOrder(merged, batch), accept)
    result = merged.result
    # Pair 0 is judged once; pair 1 fills the places.
    assert [item.params["id"] for item in result.ranked] == [10, 11, 12], batch
    assert result.rejected == Counter({search.SGPR_STAGE: 1}), batch
    assert "needs more SGPRs" in result.examples[search.SGPR_STAGE]
    if batch == 1:
      assert asked == [0, 10, 11, 12]
  # Every pair over: one emit each, and nothing is kept.
  merged = _two_pair_merged(topK=3)
  asked = []
  search.drive(search.acceptInOrder(merged, 1),
               lambda params: asked.append(params["id"]) or search.SGPR_STAGE)
  assert asked == [0, 10] and not merged.result.ranked
  assert merged.result.rejected == Counter({search.SGPR_STAGE: 2})


def test_a_fork_s_emits_stop_at_the_cap():
  from tensilelite.Components.LoopModel.Auto.report import AutoResult, Ranked
  entries = [((float(at),), 0, at, at, Ranked({"id": at}, float(at))) for at in range(40)]

  def run(stage, topK=2):
    merged = search.Merged(AutoResult(None), copy.deepcopy(entries), topK, None, 0.0,
                           search.EMITS_PER_KEPT * topK)
    asked = []
    search.drive(search.acceptInOrder(merged, 1),
                 lambda params: asked.append(params["id"]) or stage(params))
    return asked, merged.result

  # Every emit refused: 4 N emits, then the fork stops, and says so.
  asked, result = run(lambda params: "emit")
  assert asked == list(range(8)) and not result.ranked and result.emitCap == 8
  assert "cap of 8 emits" in result.reason() and "cap of 8 emits" in result.summary()
  # Solution's refusals emit nothing and do not count.
  asked, result = run(lambda params: "emit" if params["id"] % 2 else "build")
  assert len(asked) == 16 and result.rejected == Counter({"emit": 8, "build": 8})
  # Kept candidates count: two kept within the cap end the fork with no note.
  asked, result = run(lambda params: None if params["id"] in (5, 6) else "emit")
  assert [item.params["id"] for item in result.ranked] == [5, 6] and result.emitCap is None
  # The cap reached with N kept is no shortfall either.
  asked, result = run(lambda params: None if params["id"] in (6, 7) else "emit")
  assert len(result.ranked) == 2 and result.emitCap is None and len(asked) == 8


def test_an_sgpr_refusal_ends_a_single_pair_search(tuned):
  judged = []
  result = search.search(copy.deepcopy(tuned), _SEARCHED_FREE, _asm_caps(),
                         accept=lambda params: judged.append(params) or search.SGPR_STAGE)
  assert len(judged) == 1 and not result.ranked
  assert result.rejected[search.SGPR_STAGE] == 1


def test_the_writer_s_sgpr_overflow_is_its_own_stage(monkeypatch):
  from types import SimpleNamespace
  from config_harness import solutions_from_config
  from toolchain_test_helpers import toolchain_for
  from tensilelite.Components.LoopModel.Auto import expand
  from tensilelite.create_library import run

  solution, = solutions_from_config(_CONFIG, arch=_ARCH)
  monkeypatch.setattr(run, "processKernelSource",
                      lambda *args, **kwargs: SimpleNamespace(err=2, src=""))
  body, reason = expand.emittedLoop(solution, toolchain_for(_ARCH)[0])
  assert body is None
  assert expand.emitVerdict(False, reason) == search.SGPR_STAGE
  monkeypatch.setattr(run, "processKernelSource",
                      lambda *args, **kwargs: SimpleNamespace(err=1, src=""))
  assert expand.emitVerdict(*expand.emittedLoop(solution, toolchain_for(_ARCH)[0])) is False
  assert expand.emitVerdict(True, None) is True
  assert expand.candidateStage({}, {}, lambda state: state,
                               lambda solution: search.SGPR_STAGE) == search.SGPR_STAGE


def test_a_solution_built_without_the_fork_expansion_refuses_auto_select(tmp_path, monkeypatch):
  from tensilelite.Components.LoopModel.Auto import expand

  # As the Ductile backend builds them: straight from the fork, never expanded.
  monkeypatch.setattr(expand, "wanted", lambda *_args: False)
  assert _derive(_free_config(tmp_path, 1)) == []


# Parameters tier 0 reads nothing of, and what each becomes in the tests below, away from the
# unit-test config's value.
_SHARED_OTHER = {"WorkGroupMapping": 8, "WorkGroupMappingXCC": 2, "PreloadKernArgs": False,
                 "ClusterAIDMapping": -1, "SwInstructionPrefetch": 0, "GroupLoadStore": False,
                 "NumElementsPerBatchStore": 0, "StorePriorityOpt": True, "InterleaveAlpha": 0,
                 "CompactLoopStore": True, "NonTemporalD": 1}


def _with_forks(tmp_path, name, changes, autoSelect=0):
  """The unit-test config with `changes` (parameter -> list of values) stated in its forks."""
  from tensilelite import LibraryIO
  import yaml

  path = _free_config(tmp_path, autoSelect) if autoSelect else _CONFIG
  config = LibraryIO.read(path)
  forks = config["BenchmarkProblems"][0][1]["ForkParameters"]
  for parameter, values in changes.items():
    entries = [entry for entry in forks if parameter in entry]
    if entries:
      entries[0][parameter] = list(values)
    else:
      forks.append({parameter: list(values)})
  out = tmp_path / name
  out.write_text(yaml.safe_dump(config, default_flow_style=None))
  return str(out)


def test_forks_with_the_same_tier_0_inputs_are_one_search(monkeypatch):
  from tensilelite.Common.GlobalParameters import globalParameters
  from tensilelite.Components.LoopModel.Auto import expand

  keys = [("a",), ("a",), ("b",), None, ("a",), ("c",), None, ("b",)]
  assert expand.searches(keys) == [(0, [0, 1, 4]), (2, [2, 7]), (3, [3]), (5, [5]), (6, [6])]
  # LoopModelAutoSelectShare: False searches every fork.
  alone = [(index, [index]) for index in range(len(keys))]
  assert expand.searches(keys, share=False) == alone
  monkeypatch.setitem(globalParameters, "LoopModelAutoSelectShare", False)
  assert expand.searches(keys) == alone


def test_tier_0_inputs_are_n_the_free_parameters_and_each_split_pair_s_derived_inputs(
    monkeypatch):
  from tensilelite.Components.LoopModel.Auto import expand

  class Built:
    def __init__(self, state):
      self._state = dict(state, LoopIters=4)

  monkeypatch.setattr(expand.space, "freeParams", lambda state: ("PrefetchLocalReadA",))
  monkeypatch.setattr(expand, "splitPairs", lambda pristine, free: [{"TDMSplitA": 0},
                                                                     {"TDMSplitA": 1}])
  pristine = {"PrefetchLocalReadA": -1, "DepthU": 256, "WorkGroupMapping": 1, expand.KEY: 2}
  n, free, derived = expand.tier0Inputs(pristine, 2, lambda state: None if state["TDMSplitA"]
                                        else Built(state))
  assert (n, free) == (2, ("PrefetchLocalReadA",)) and derived[1] is None
  inputs = dict(derived[0])
  assert set(inputs) == expand.TIER0_INPUTS
  assert inputs["DepthU"] == 256 and inputs["LoopIters"] == 4 and inputs["MacroTile0"] is None
  # A parameter tier 0 does not read leaves the key as it is; one it reads changes it.
  key = expand.tier0Inputs(pristine, 2, Built)
  assert expand.tier0Inputs(dict(pristine, WorkGroupMapping=8), 2, Built) == key
  assert expand.tier0Inputs(dict(pristine, DepthU=512), 2, Built) != key
  assert expand.tier0Inputs(dict(pristine, DepthU=512), 3, Built) != key
  monkeypatch.setattr(expand.space, "freeParams", lambda state: ())
  assert expand.tier0Inputs(pristine, 2, Built) is None


class _Reads(dict):
  """A derived state that records the keys read of it into `seen`."""
  seen = set()

  def __getitem__(self, key):
    _Reads.seen.add(key)
    return dict.__getitem__(self, key)

  def get(self, key, default=None):
    _Reads.seen.add(key)
    return dict.get(self, key, default)

  def __contains__(self, key):
    _Reads.seen.add(key)
    return dict.__contains__(self, key)

  def setdefault(self, key, default=None):
    _Reads.seen.add(key)
    return dict.setdefault(self, key, default)

  def pop(self, key, *default):
    _Reads.seen.add(key)
    return dict.pop(self, key, *default)


class _CopiesReads(type):
  def __instancecheck__(cls, value):
    return isinstance(value, dict)


class _ReadingDict(metaclass=_CopiesReads):
  """`dict` for the modules that copy a state: the copy records reads too."""

  def __new__(cls, value=(), **more):
    copied = _Reads(dict.copy(value) if isinstance(value, dict) else dict(value))
    dict.update(copied, more)
    return copied


@pytest.mark.parametrize("group", [None, 0, 1, 2], ids=["tuned_mxf8", "bf16", "f8", "mxf8"])
def test_tier_0_reads_nothing_of_a_state_outside_its_inputs(group, tmp_path, monkeypatch):
  from tensilelite import LibraryIO
  from tensilelite.Components.LoopModel import Theta
  from tensilelite.Components.LoopModel.Auto import expand
  import yaml

  path = _CONFIG
  if group is not None:
    loaded = LibraryIO.read(_AUTOSELECT_TEST)
    problem = loaded["BenchmarkProblems"][group]
    problem[1]["ForkParameters"] = [
        entry for entry in problem[1]["ForkParameters"] if "LoopModelAutoSelect" not in entry
    ]
    loaded["BenchmarkProblems"] = [problem]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(loaded, default_flow_style=None))
  derived = dict(_derive(str(path))[0])
  pristine = {name: (-1 if name in _SEARCHED_FREE else value) for name, value in derived.items()}

  def rank():
    merged = search.mergedSplits(pristine, set(_SEARCHED_FREE), lambda _state: _Reads(derived),
                                 _asm_caps(), topK=8)
    return [(entry[0], entry[4].params) for entry in merged.entries]

  ranked = rank()
  _Reads.seen = set()
  monkeypatch.setattr(evaluate, "dict", _ReadingDict, raising=False)
  monkeypatch.setattr(Theta, "dict", _ReadingDict, raising=False)
  # Recording changes nothing it ranks.
  assert rank() == ranked and ranked
  # The problem type and the ISA's caps are one benchmark step's, the same for all its forks.
  assert _Reads.seen - {"ProblemType", "asmCaps"} <= expand.TIER0_INPUTS


def test_a_parameter_outside_tier_0_s_inputs_leaves_tier_0_as_it_is(tmp_path, tuned):
  from tensilelite.Components.LoopModel.Auto import expand

  assert not expand.TIER0_INPUTS & set(_SHARED_OTHER)

  def tier0(state):
    (ranked, *_), _rejected, _examples = search._tier0(dict(state), set(), hw.GFX1250,
                                                       hw.GFX1250.maxVgpr)
    return tuple(ranked)

  base = tier0(tuned)
  for name, value in sorted(_SHARED_OTHER.items()):
    (state,) = _derive(_with_forks(tmp_path, name + ".yaml", {name: [value]}))
    assert state[name] == value != tuned[name], name
    assert expand.inputsOf(state) == expand.inputsOf(tuned), name
    # The model gives the kernel the same score, overlap, units, VGPRs and copies (`Tier0`).
    assert tier0(state) == base, name
  # One it reads is another search.
  (state,) = _derive(_with_forks(tmp_path, "gl2.yaml", {"PrefetchGL2": [0]}))
  assert state["PrefetchGL2"] != tuned["PrefetchGL2"]
  assert expand.inputsOf(state) != expand.inputsOf(tuned)


@pytest.mark.parametrize("name,value", [(None, None), *sorted(_SHARED_OTHER.items())],
                         ids=["base", *sorted(_SHARED_OTHER)])
def test_a_shared_parameter_can_change_whether_a_kernel_emits(tmp_path, name, value):
  from config_harness import emit_kernels_from_config

  path = _CONFIG if name is None else _with_forks(tmp_path, name + ".yaml", {name: [value]})
  (_base, _source, err), = emit_kernels_from_config(path, limit=None, arch=_ARCH,
                                                    canonical=False)
  # The tuned kernel sits at its register budgets, and how C is stored can take it over one,
  # though tier 0 ranks it the same.  That is why a fork that shares a ranking judges each
  # candidate with its own build and emit (`expand.ForkPlan.share`).
  assert (not err) == (name != "StorePriorityOpt")


def test_a_fork_that_shares_a_ranking_keeps_what_its_own_search_would(monkeypatch):
  from tensilelite.Components.LoopModel.Auto import expand
  from tensilelite.Components.LoopModel.Auto.report import AutoResult, Ranked

  name = "PrefetchLocalReadA"
  values = (5, 4, 3, 1)
  ranked = []

  def merged(pristine, free, deriveProbe, asmCaps, topK, **options):
    ranked.append(pristine["WorkGroupMapping"])
    entries = [((1000.0,), 0, at, at, Ranked({name: value}, 1000.0))
               for at, value in enumerate(values)]
    return search.Merged(AutoResult(None), entries, topK, None, 0.0)

  class Built(dict):
    _state = {}

  monkeypatch.setattr(expand, "mergedSplits", merged)
  monkeypatch.setattr(expand.space, "freeParams", lambda state: (name,))
  first = {name: -1, "WorkGroupMapping": 1, "LoopModelAutoSelect": 2, "ISA": (12, 5, 0)}
  other = dict(first, WorkGroupMapping=8)
  built = []

  def build(state):
    # For the sharing fork, 4 does not build and 5 does not emit.
    built.append(dict(state))
    return None if state[name] == 4 else Built(state)

  def emits(solution):
    return solution[name] != 5

  def judge(plan, build, emits):
    expand.drive(plan.acceptance(batch=1),
                 lambda params: expand.candidateStage(plan.pristine, params, build, emits))
    return plan.finish()

  plan = expand.planFork(first, 2, Built, None)
  shared = plan.share(other, build)
  choices, result = judge(shared, build, emits)
  assert ranked == [1]
  assert choices == [{name: 3}, {name: 1}]
  assert dict(result.rejected) == {"build": 1, "emit": 1}
  # Each candidate is built as the sharing fork states it, with the search cleared.
  assert all(state["WorkGroupMapping"] == 8 and state["LoopModelAutoSelect"] == 0
             for state in built)
  # The searched fork keeps its own, whichever is judged first.
  assert judge(plan, Built, lambda solution: True)[0] == [{name: 5}, {name: 4}]
  # A search of its own keeps the same as the shared ranking did.
  own, ownResult = expand.expandFork(other, 2, build, None, emits=emits)
  assert own == choices and dict(ownResult.rejected) == dict(result.rejected)


def test_auto_select_searches_once_for_forks_that_share(tmp_path, capfd):
  shared = {"WorkGroupMapping": [1, 8], "ClusterAIDMapping": [-2, -1]}
  states = _derive(_with_forks(tmp_path, "shared.yaml", shared, autoSelect=2))
  out = capfd.readouterr().out
  assert "LoopModelAutoSelect: 1 search(es) for 4 fork(s)" in out
  # Four forks of two kernels each, every fork with the search's two candidates.
  assert len(states) == 8
  chosen = {}
  for state in states:
    fork = (int(state["WorkGroupMapping"]), int(state["ClusterAIDMapping"]))
    chosen.setdefault(fork, []).append(tuple(int(state[name]) for name in sorted(_SEARCHED_FREE)))
  assert len(chosen) == 4 and len(set(map(tuple, chosen.values()))) == 1
  assert len(set(next(iter(chosen.values())))) == 2


_AUTOSELECT_TEST = os.path.join(os.path.dirname(__file__), "..", "common", "gemm", "gfx12",
                                "ulm_autoselect_gfx1250.yaml")


def test_the_autoselect_test_searches_once_per_tier_0_input(tmp_path, capfd):
  # Its BF16 group forks DepthU, which tier 0 reads, and WorkGroupMapping, which it does not.
  from tensilelite import LibraryIO
  from tensilelite.Components.LoopModel.Auto import expand
  import yaml

  config = LibraryIO.read(_AUTOSELECT_TEST)
  config["BenchmarkProblems"] = config["BenchmarkProblems"][:1]
  forks = {name: values for entry in config["BenchmarkProblems"][0][1]["ForkParameters"]
           for name, values in entry.items()}
  assert config["BenchmarkProblems"][0][0]["DataType"] == "b"
  assert forks["DepthU"] == [64, 128] and forks["WorkGroupMapping"] == [1, 8]
  assert "DepthU" in expand.TIER0_INPUTS and "WorkGroupMapping" not in expand.TIER0_INPUTS
  path = tmp_path / "bf16.yaml"
  path.write_text(yaml.safe_dump(config, default_flow_style=None))
  states = _derive(str(path))
  assert "LoopModelAutoSelect: 2 search(es) for 4 fork(s)" in capfd.readouterr().out
  chosen = {}
  for state in states:
    fork = (int(state["DepthU"]), int(state["WorkGroupMapping"]))
    chosen.setdefault(fork, []).append(tuple(int(state[name]) for name in sorted(_SEARCHED_FREE)))
  # Every fork keeps its search's two candidates; the two WorkGroupMappings of a DepthU agree.
  assert sorted(chosen) == [(64, 1), (64, 8), (128, 1), (128, 8)]
  assert all(len(set(kept)) == 2 for kept in chosen.values())
  for depthU in (64, 128):
    assert chosen[(depthU, 1)] == chosen[(depthU, 8)]


def test_evaluate_exact_refusal_stages_and_params(tuned, monkeypatch):
  caps = _asm_caps()
  costs = hw.GFX1250

  ev_ok = evaluate.exact(tuned, _TUNED_ORDER, _TUNED, costs, caps)
  assert ev_ok.feasible
  merged = ev_ok.params()
  assert merged["WmmaInnerOrder"] == _TUNED_ORDER.inner
  assert merged["VgprAllocA"] == _TUNED.a.va

  bad_order = space.OrderChoice(inner=99, outer=3, factorM=2, factorN=2, factorK=1)
  assert evaluate.applyOrder(tuned, bad_order)[0] is None
  ev_order = evaluate.exact(tuned, bad_order, _TUNED, costs, caps)
  assert ev_order.stage == "order" and ev_order.reason

  with monkeypatch.context() as mp:
    mp.setattr(evaluate, "assignRegisters", lambda _k: (_ for _ in ()).throw(ValueError("bad reg")))
    ev_reg = evaluate.exact(tuned, _TUNED_ORDER, _TUNED, costs, caps)
    assert ev_reg.stage == "registers" and "bad reg" in ev_reg.reason

  with monkeypatch.context() as mp:
    mp.setattr(evaluate, "localReadPrefetchRejections", lambda _k, _v3: [("bad plr", True)])
    ev_plr = evaluate.exact(tuned, _TUNED_ORDER, _TUNED, costs, caps)
    assert ev_plr.stage == "local-read-prefetch" and ev_plr.reason == "bad plr"

  with monkeypatch.context() as mp:
    mp.setattr(evaluate, "buildTheta", lambda _k, _c: (_ for _ in ()).throw(ZeroDivisionError("z")))
    ev_theta = evaluate.exact(tuned, _TUNED_ORDER, _TUNED, costs, caps)
    assert ev_theta.stage == "theta" and "ZeroDivisionError" in ev_theta.reason

  with monkeypatch.context() as mp:
    class _FakeQT:
      def __init__(self, _t, _s):
        pass
      def refusals(self):
        return ["pref-fail"]
    mp.setattr(evaluate, "QuantityTable", _FakeQT)
    ev_pref = evaluate.exact(tuned, _TUNED_ORDER, _TUNED, costs, caps)
    assert ev_pref.stage == "prefetch" and ev_pref.reason == "pref-fail"

  with monkeypatch.context() as mp:
    mp.setattr(evaluate, "gprCount", lambda *_a: (_ for _ in ()).throw(RuntimeError("gpr boom")))
    ev_gpr = evaluate.exact(tuned, _TUNED_ORDER, _TUNED, costs, caps)
    assert ev_gpr.stage == "registers" and "gpr boom" in ev_gpr.reason


def test_loopmodel_autoselect_cli_rank_and_main(tmp_path, monkeypatch, capsys):
  import json
  import yaml
  from tensilelite import LibraryIO
  from tensilelite.Utilities import loopmodel_autoselect as cli

  with pytest.raises(SystemExit, match="unknown architecture"):
    cli._toolchain("not_a_gpu")

  # Make a small free-parameter config from _AUTOSELECT_TEST's BF16 group (1 fork).
  config = LibraryIO.read(_AUTOSELECT_TEST)
  problem = config["BenchmarkProblems"][0]
  problem[1]["ForkParameters"] = [
      {"DepthU": [64]} if "DepthU" in entry
      else {"WorkGroupMapping": [1]} if "WorkGroupMapping" in entry
      else entry
      for entry in problem[1]["ForkParameters"]
      if "LoopModelAutoSelect" not in entry
  ]
  config["BenchmarkProblems"] = [problem]
  in_yaml = tmp_path / "in.yaml"
  out_yaml = tmp_path / "out.yaml"
  in_yaml.write_text(yaml.safe_dump(config, default_flow_style=None))

  # Exercise rank() and main() end-to-end, including --include (both valid and refused).
  include_valid = {"WmmaInnerOrder": 1, "WmmaOuterOrder": 2, "WmmaFactorM": 1, "WmmaFactorN": 1}
  cli.main([
      str(in_yaml), "--out", str(out_yaml), "--top-k", "2", "--arch", _ARCH,
      "--include", json.dumps(include_valid),
      "--include", json.dumps({"WmmaInnerOrder": 99}),
  ])
  captured = capsys.readouterr()
  assert "wrote %s" % out_yaml in captured.out
  assert "Solution refuses it" in captured.err
  written = LibraryIO.read(str(out_yaml))
  groups = [entry["Groups"] for entry in written["BenchmarkProblems"][0][1]["ForkParameters"]
            if isinstance(entry, dict) and "Groups" in entry]
  assert len(groups) == 1 and len(groups[0][0]) >= 2

  # Fork with no free parameters is skipped by rank().
  fixed_cfg = LibraryIO.read(_CONFIG)
  fixed_cfg["BenchmarkProblems"][0][1]["ForkParameters"].append({"WmmaFactorK": [1]})
  fixed_yaml = tmp_path / "fixed.yaml"
  fixed_yaml.write_text(yaml.safe_dump(fixed_cfg, default_flow_style=None))
  _cfg, ranked_fixed, _inc = cli.rank(str(fixed_yaml), topK=2, arch=_ARCH)
  assert ranked_fixed == []

  # main() exits when no fork has a buildable candidate and no --include is given.
  monkeypatch.setattr(cli, "rank", lambda *_a, **_kw: (config, [], []))
  with pytest.raises(SystemExit, match="no fork has a buildable candidate"):
    cli.main([str(in_yaml), "--out", str(tmp_path / "empty.yaml")])

