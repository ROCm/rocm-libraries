# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Named LoopModel quantities: the formulas and the one table that selects among them."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product as cartesian_product
from math import gcd
from typing import Any, Mapping, Optional

from . import geometry
from .loopir import DS_LOAD, SHARED, TENSOR_LOAD


# --- named scalar policy -------------------------------------------------------------------


def concurrent_regions(theta, operand) -> int:
    """C — storage regions simultaneously live for this operand."""
    order = [axis.name for axis in theta.inner_axes()]
    extents = {
        axis.name: int(axis.extent.constant_value)
        for axis in theta.inner_axes()
    }
    varying = set(geometry.varying_axes(theta, operand))
    invariant = [
        index
        for index, name in enumerate(order)
        if name not in varying and max(1, extents.get(name, 1)) > 1
    ]
    if not invariant:
        return 1
    outermost = min(invariant)
    span = getattr(operand, "region_span", {}) or {}
    live = 1
    for name in (getattr(operand, "region_axes", ()) or ()):
        if name in order and order.index(name) > outermost:
            live *= max(
                1,
                max(1, int(extents.get(name, 1)))
                // max(1, int(span.get(name, 1))),
            )
    return max(1, live)


def group_live_peak(theta, operand, group, post_war=True, off=None) -> int:
    """Live PU-sized slots for one group under the current refill policy."""
    if off is None:
        if post_war:
            return concurrent_regions(theta, operand)
        off = selected_distance(theta, operand)
    if off <= 0:
        return 1
    stride = geometry.group_register_positions(theta, operand)
    return (
        1 + -(-int(off) // max(1, stride))
    ) * concurrent_regions(theta, operand)


def derived_group_reuse_floor(theta, operand, group) -> int:
    """Reuse floor derived from the operand's unprefetched lifetime windows."""
    cache = getattr(theta, "_derived_group_reuse_floor_cache", None)
    if cache is None:
        cache = {}
        setattr(theta, "_derived_group_reuse_floor_cache", cache)
    cache_key = (
        operand.name,
        tuple(operand.fragment.groups()),
        getattr(operand.fragment, "grouping_mode", None),
        group,
    )
    if cache_key in cache:
        return cache[cache_key]
    labels = operand.fragment.groups()
    group_number = labels.index(group) if group in labels else 0
    axes = [axis.name for axis in geometry.presence_axes(theta, operand)]
    intervals = {}
    for time, step in enumerate(geometry._inner_steps(theta)):
        coord = {name: step.get(name, 0) for name in axes}
        if geometry.group_index(theta, operand, coord) != group_number:
            continue
        source = tuple(coord[name] for name in axes)
        first, _last = intervals.get(source, (time, time))
        intervals[source] = (first, time)

    maximum = geometry.ring_period(theta, operand)
    for width in range(1, maximum + 1):
        slot = geometry.ring_slot(theta, operand, group, width)
        by_register = {}
        for source, live in intervals.items():
            coord = dict(zip(axes, source))
            register_key = (
                slot.evaluate(coord),
                geometry.unit_tile_index(theta, operand, coord),
            )
            by_register.setdefault(register_key, []).append(live)
        if all(
            previous[1] < current[0]
            for lives in by_register.values()
            for previous, current in zip(
                sorted(lives),
                sorted(lives)[1:],
            )
        ):
            cache[cache_key] = width
            return width
    cache[cache_key] = maximum
    return maximum


def group_reuse_floor(
    theta,
    operand,
    group,
    charge_lead=True,
    lead=None,
) -> int:
    """Smallest ring retaining one read across every consumer pass."""
    if geometry.vgpr_group_axis(theta, operand) is None:
        return derived_group_reuse_floor(theta, operand, group)
    cache = getattr(theta, "_group_reuse_floor_cache", None)
    if cache is None:
        cache = {}
        setattr(theta, "_group_reuse_floor_cache", cache)
    cache_key = (
        operand.name,
        tuple(operand.fragment.groups()),
        getattr(operand.fragment, "grouping_mode", None),
        group,
        charge_lead,
        lead,
    )
    if cache_key in cache:
        return cache[cache_key]
    labels = operand.fragment.groups()
    group_number = labels.index(group) if group in labels else 0
    axes = [axis.name for axis in geometry.presence_axes(theta, operand)]
    intervals = {}
    for time, step in enumerate(geometry._inner_steps(theta)):
        coord = {name: step.get(name, 0) for name in axes}
        if geometry.group_index(theta, operand, coord) != group_number:
            continue
        source = tuple(coord[name] for name in axes)
        first, _last = intervals.get(source, (time, time))
        intervals[source] = (first, time)

    maximum = geometry.ring_period(theta, operand)
    read_order = sorted(intervals, key=lambda source: intervals[source][0])
    at = {source: index for index, source in enumerate(read_order)}
    if lead is None:
        lead = selected_distance(theta, operand)
    in_flight = max(1, int(lead) + 1)
    for width in range(1, maximum + 1):
        slot = geometry.ring_slot(theta, operand, group, width)
        by_register = {}
        for source, live in intervals.items():
            coord = dict(zip(axes, source))
            register_key = (
                slot.evaluate(coord),
                geometry.unit_tile_index(theta, operand, coord),
            )
            refill = (
                intervals[read_order[max(0, at[source] - lead)]][0]
                if charge_lead
                else live[0]
            )
            by_register.setdefault(register_key, []).append(
                (live[0], live[1], refill)
            )
        if all(
            previous[1] < current[2]
            for lives in by_register.values()
            for previous, current in zip(
                sorted(lives),
                sorted(lives)[1:],
            )
        ):
            cache[cache_key] = max(width, in_flight)
            return cache[cache_key]
    cache[cache_key] = max(maximum, in_flight)
    return cache[cache_key]


def _raw_read_ahead(theta, operand) -> int:
    """Operand PLR request in grouped-prefetch units."""
    if not operand.movements:
        return 0
    axis = geometry.prefetch_axis_name(theta, operand)
    if axis is None:
        return 0
    return max(
        0,
        int(theta.off_at(operand.name, DS_LOAD, axis) or 0),
    )


def _ring_slot_cap(theta, operand, depths, want) -> int:
    """Deepest lead whose warm-up still lands every tile in a register of its own.

    `prefetch_capacity` counts BUFFERS against a lead counted in LEVEL STEPS, and the two agree
    only while one step advances the ring by one slot.  Where the read-ahead level is OUTER to a
    ring axis -- the outer order promoting a free role whose own factor is 1, so the nest hoists
    the tile axis over the reduction -- one step sweeps that axis and lands a generation in EVERY
    slot, so the prologue wraps and overwrites the fill its first consumer reads.
    """
    leaders = preload_leaders(theta, operand)
    if not leaders or want <= 0:
        return max(0, int(want))
    unit = max(1, geometry.group_prefetch_unit_positions(theta, operand))
    labels = operand.fragment.groups()
    # EACH TILE IS CHECKED AGAINST THE RING OF THE GROUP IT LANDS IN, not against every ring:
    # a partitioned operand warms one leader per group and its narrowest ring holds only its own.
    rings = {
        group: geometry.ring_slot(
            theta, operand, group,
            max(1, int(depths.register_buffers(operand.name, group))))
        for group in labels
    }
    while want > 0:
        warmed = leaders[: min(len(leaders), int(want) * unit)]
        try:
            seen = {
                (group, int(rings[group].evaluate(coord)),
                 int(geometry.unit_tile_index(theta, operand, coord)))
                for coord in warmed
                for group in (labels[min(max(0, geometry.group_index(theta, operand, coord)),
                                         len(labels) - 1)],)
            }
        except Exception:  # an axis the slot names is unbound here: leave the capacity alone
            return want
        if len(seen) == len(warmed):
            break
        want -= 1
    return want


def requested_read_ahead(theta, operand, depths=None) -> int:
    """Selected operand lead, optionally capped by register and staging capacity."""
    want = _raw_read_ahead(theta, operand)
    if not want:
        return 0

    if geometry.reloads_whole_set(theta, operand):
        outer = theta.summation_chunk_name()
        staged = (
            theta.off_at(operand.name, TENSOR_LOAD, outer)
            if outer is not None
            else 0
        )
        per_chunk = Fraction(
            geometry.rotation_unit_tiles(theta, operand),
            geometry.group_prefetch_unit_tiles(theta, operand),
        )
        staged_units = max(0, staged - 1) * per_chunk
        want = min(
            want,
            staged_units.numerator // staged_units.denominator,
        )

    if depths is None:
        return want
    want = min(want, prefetch_capacity(operand, depths))
    want = _ring_slot_cap(theta, operand, depths, want)
    return _preload_cap(theta, operand, _staged_prefetch_cap(theta, operand, want))


def _preload_cap(theta, operand, want) -> int:
    """Deepest lead the prologue can warm.

    The retimed steady read issues `prefetch_distance_for` positions ahead, so that many
    positions must hold data when the loop starts, and the warm-up has one tile per carrier
    to fill them with -- each covering the carrier's own step of the walk.
    """
    positions = (
        len(preload_leaders(theta, operand))
        * geometry.carrier_walk_step(theta, operand)
    )
    while want > 0 and prefetch_distance_for(theta, operand, want) > positions:
        want -= 1
    return _shift_cap(theta, operand, want)


def _read_walk(theta, operand):
    """`(positions the walk reads at, its span)` -- every position unless a merge thins them."""
    extents = geometry.transfer_extents(theta, operand)
    strides, span = geometry.axis_strides(
        theta, set(geometry.reload_modes(theta, operand)), extents
    )
    terms = geometry.position_terms(strides, geometry.read_coverage(theta, operand))
    span = max(1, int(span))
    return {
        sum(
            int(coefficient) * (int(coord.get(name, 0)) // divisor)
            for name, coefficient, divisor in terms
        ) % span
        for coord in preload_leaders(theta, operand)
    }, span


def _shift_cap(theta, operand, want) -> int:
    """Deepest lead whose shift still lands every read on a position the walk reads at.

    A merge whose axes are not adjacent in the walk scatters its carriers unevenly, and then
    running ahead maps one carrier's read onto another's while a third is never read at all.
    """
    positions, span = _read_walk(theta, operand)
    while want > 0:
        distance = prefetch_distance_for(theta, operand, want)
        if all((position + distance) % span in positions for position in positions):
            break
        want -= 1
    return want


def prefetch_capacity(operand, depths) -> int:
    """Register capacity in grouped-prefetch units."""
    return sum(
        depths.register_buffers(operand.name, group)
        for group in operand.fragment.groups()
    )


def copy_leads_read(copy_offset, crossed, shared) -> bool:
    """The tensor load has reached the chunk this read crosses, and one LDS buffer is free.

    ``shared`` is the buffer count. ``copy_offset`` is how many chunks the load has moved.
    """
    return (int(crossed) >= 1
            and int(copy_offset) == int(crossed)
            and int(shared) > int(copy_offset))


def _staged_prefetch_cap(theta, operand, want) -> int:
    """Deepest local-read lead whose source chunk has reached LDS."""
    outer = theta.summation_chunk_name()
    if outer is None or not any(
        hop.dst is SHARED for hop in operand.movements
    ):
        return max(0, int(want))
    copy_offset = theta.off_at(operand.name, TENSOR_LOAD, outer)
    shared = lds_buffers(theta, operand)
    for steps in range(max(0, int(want)), -1, -1):
        crossed = chunks_crossed(theta, operand, steps)
        if crossed <= 0:
            return steps
        can_lead = copy_leads_read(copy_offset, crossed, shared)
        need = crossed if can_lead else crossed + 1
        if copy_offset >= need:
            return steps
    return 0


def _free_tile_index_seq(theta, operand, steps):
    free = set(geometry.free_names(theta, operand))
    free_axes = [
        axis for axis in theta.inner_axes() if axis.name in free
    ]
    sequence = []
    for step in steps:
        index = 0
        for position, axis in enumerate(free_axes):
            inner = 1
            for nested in free_axes[position + 1 :]:
                inner *= int(nested.extent.constant_value)
            index += step.get(axis.name, 0) * inner
        sequence.append(index)
    return sequence


def resident_free_tiles(theta, operand) -> int:
    """Peak free tiles resident under the selected operand lead."""
    steps = geometry._inner_steps(theta)
    steps_per_trip = len(steps)
    if steps_per_trip == 0:
        return 1
    offset = requested_read_ahead(theta, operand)
    sequence = _free_tile_index_seq(theta, operand, steps)
    if not any(sequence):
        return 1
    generations = {}
    for trip in range(3):
        for index, value in enumerate(sequence):
            step = trip * steps_per_trip + index
            generations.setdefault((trip, value), [step, step])[1] = step
    intervals = [
        (first - offset, second)
        for first, second in generations.values()
    ]
    peak = 0
    for point in range(steps_per_trip, 2 * steps_per_trip):
        peak = max(
            peak,
            sum(
                1
                for first, second in intervals
                if first <= point <= second
            ),
        )
    return max(1, peak)


def lds_buffers(theta, operand) -> int:
    """S — LDS ring depth in reduction-chunk buffers."""
    if not any(hop.dst is SHARED for hop in operand.movements):
        raise RuntimeError(
            f"{operand.name} has no shared placement "
            f"(hops={[f'{hop.src}->{hop.dst}' for hop in operand.movements]}), "
            "so S_shared is undefined for it -- the caller should have guarded "
            "on the operand touching SHARED before asking for a shared-ring depth."
        )
    outer = theta.summation_chunk_name()
    offset = (
        theta.off_at(operand, TENSOR_LOAD, outer)
        if outer is not None
        else 0
    )
    if operand.lds_buffers:
        return max(1, int(operand.lds_buffers))
    return max(1, max(0, offset))


def ring_positions(theta, operand, extra_axes=()) -> int:
    """P — ring positions traversed by one trip."""
    return geometry.ring_period(theta, operand, extra_axes)


def ring_trip_copies(theta, depths) -> int:
    """N_copy — trips required for every register ring to close."""
    copies = 1
    for operand in theta.operands:
        if operand.is_output or not (
            operand.movements and operand.fragment
        ):
            continue
        period = max(1, ring_positions(theta, operand))
        for group in operand.fragment.groups():
            buffers = depths.register_buffers(operand.name, group)
            turns = max(1, buffers // gcd(buffers, period))
            copies = copies * turns // gcd(copies, turns)
    return max(1, copies)


def chunks_crossed(theta, operand, prefetch_steps):
    """X = floor((Span - 1 + D) / Span)."""
    if prefetch_steps <= 0:
        return 0
    distance = prefetch_distance_for(
        theta,
        operand,
        prefetch_steps,
    )
    if distance <= 0:
        return 0
    _strides, span = geometry.axis_strides(
        theta,
        geometry.reload_modes(theta, operand),
        geometry.transfer_extents(theta, operand),
    )
    span = max(1, span)
    return (span - 1 + distance) // span


def prefetch_distance_for(theta, operand, prefetch_steps) -> int:
    """D = L * U * W in walk positions."""
    if not prefetch_steps:
        return 0
    return (
        int(prefetch_steps)
        * geometry.group_prefetch_unit_positions(theta, operand)
        * geometry.carrier_walk_step(theta, operand)
    )


def selected_distance(theta, operand) -> int:
    """D of the selected lead, before any register or staging cap."""
    return prefetch_distance_for(theta, operand, requested_read_ahead(theta, operand))


# --- register timeline policy ---------------------------------------------------------------


SAFE = "safe"
IN_PLACE = "inplace"
CLOBBER = "clobber"
TRIPS_WALKED = 3


@dataclass(frozen=True, order=True)
class Generation:
    """Load generation and coordinates that the load did not move."""

    trip: int
    position: int
    pinned: tuple


@dataclass(frozen=True, order=True)
class Event:
    """One register load or read."""

    time: int
    is_load: bool
    generation: Generation


@dataclass(frozen=True)
class RegisterTimeline:
    """Per-register events over the policy's three-trip horizon."""

    events: dict
    steps: tuple
    steps_per_trip: int

    def is_steady(self, time) -> bool:
        return self.steps_per_trip <= time < 2 * self.steps_per_trip


@dataclass(frozen=True)
class _RingWalk:
    varying: tuple
    varying_strides: dict
    reload_strides: dict
    reload_span: int
    extents: dict
    fan_axes: tuple
    pinned_axes: tuple
    ring: tuple
    buffers: int

    def register_of(self, coord, trip=0):
        slot, place = 0, 1
        for name, extent in reversed(self.ring):
            slot += coord.get(name, 0) * place
            place *= extent
        return (
            tuple(coord.get(name, 0) for name in self.fan_axes),
            (slot + trip * place) % max(1, self.buffers),
        )

    def position(self, coord):
        return sum(
            self.varying_strides[name] * coord[name]
            for name in self.varying
        )

    def reload_position(self, coord):
        return sum(
            self.reload_strides[name] * coord[name]
            for name in self.reload_strides
        )

    def advanced(self, coord, position):
        result = dict(coord)
        result.update(
            {
                name: (
                    position // self.reload_strides[name]
                )
                % max(1, self.extents.get(name, 1))
                for name in self.reload_strides
            }
        )
        return result


def _ring_walk(theta, operand, group, buffers, varying):
    reload_axes = geometry.reload_modes(theta, operand) or varying
    varying_strides, _ = geometry.axis_strides(theta, varying)
    reload_strides, reload_span = geometry.axis_strides(
        theta,
        reload_axes,
    )
    summation = set(geometry.summation_names(theta))
    ring = tuple(geometry.ring_axes(theta, operand, group))
    ring_names = {name for name, _extent in ring}
    return _RingWalk(
        varying=tuple(varying),
        varying_strides=varying_strides,
        reload_strides=reload_strides,
        reload_span=reload_span,
        extents={
            axis.name: int(axis.extent.constant_value)
            for axis in theta.inner_axes()
        },
        fan_axes=tuple(
            name
            for name in varying
            if name not in summation and name not in ring_names
        ),
        pinned_axes=tuple(
            name for name in varying if name not in reload_strides
        ),
        ring=ring,
        buffers=buffers,
    )


def _build_register_timeline(
    theta,
    operand,
    group,
    buffers,
    distance,
    at,
):
    varying = geometry.varying_axes(theta, operand)
    if not varying or not distance:
        return None
    walk = _ring_walk(theta, operand, group, buffers, varying)
    steps = geometry._inner_steps(theta)
    per_trip = len(steps)
    labels = operand.fragment.groups()
    group_number = labels.index(group) if group in labels else 0
    loaded_positions = set()
    static_steps = []
    for index, step in enumerate(steps):
        coord = {name: step.get(name, 0) for name in walk.varying}
        pinned = tuple(coord[name] for name in walk.pinned_axes)
        reload_position = walk.reload_position(coord)
        read = (
            (coord, reload_position, pinned)
            if geometry.group_index(theta, operand, coord) == group_number
            else None
        )
        load = None
        if not at or all(
            step.get(name, 0) == value
            for name, value in at.items()
        ):
            position = walk.position(coord)
            if position not in loaded_positions:
                loaded_positions.add(position)
                reached = reload_position + distance
                target = walk.advanced(coord, reached)
                if (
                    geometry.group_index(theta, operand, target)
                    == group_number
                ):
                    load = target, reached, pinned
        static_steps.append((index, read, load))

    events = {}
    reload_span = max(1, walk.reload_span)
    for trip in range(TRIPS_WALKED):
        for index, read, load in static_steps:
            time = trip * per_trip + index
            if read is not None:
                coord, position, pinned = read
                events.setdefault(
                    walk.register_of(coord, trip),
                    [],
                ).append(
                    Event(
                        time,
                        False,
                        Generation(trip, position, pinned),
                    )
                )
            if load is not None:
                target, reached, pinned = load
                reached_trip = trip + reached // reload_span
                events.setdefault(
                    walk.register_of(target, reached_trip),
                    [],
                ).append(
                    Event(
                        time,
                        True,
                        Generation(
                            reached_trip,
                            reached % reload_span,
                            pinned,
                        ),
                    )
                )
    return RegisterTimeline(
        {
            register: tuple(register_events)
            for register, register_events in events.items()
        },
        tuple(steps),
        per_trip,
    )


def _register_timeline(
    theta,
    operand,
    group,
    buffers,
    distance,
    at=None,
):
    """Return the cached timeline for one placement request."""
    key = (
        operand.name,
        group,
        int(buffers),
        int(distance),
        tuple(sorted((at or {}).items())),
    )
    if key not in theta._register_timeline_cache:
        theta._register_timeline_cache[key] = _build_register_timeline(
            theta,
            operand,
            group,
            buffers,
            distance,
            at,
        )
    return theta._register_timeline_cache[key]


def _uses_before_load(timeline):
    stale = {}
    for register, events in timeline.events.items():
        loaded = None
        for event in sorted(events):
            if event.is_load:
                loaded = event.generation
            elif (
                loaded is not None
                and timeline.is_steady(event.time)
                and loaded != event.generation
            ):
                stale.setdefault(register, []).append(
                    (event.time, event.generation, loaded)
                )
    return stale


def _overwrites_live_register(timeline):
    conflicts = {}
    for register, events in timeline.events.items():
        loads = sorted(event for event in events if event.is_load)
        reads = [event for event in events if not event.is_load]
        for order, load in enumerate(loads):
            if not order or not timeline.is_steady(load.time):
                continue
            overwritten = loads[order - 1].generation
            if overwritten == load.generation:
                continue
            still_read = sorted(
                read.time
                for read in reads
                if read.generation == overwritten
                and read.time >= load.time
            )
            if still_read:
                conflicts.setdefault(register, []).append(
                    (load.time, still_read)
                )
    return conflicts


def register_reuse_verdict(
    theta,
    operand,
    group,
    buffers,
    distance,
    at=None,
) -> str:
    """Return SAFE, IN_PLACE, or CLOBBER for one register timeline."""
    timeline = _register_timeline(
        theta,
        operand,
        group,
        buffers,
        distance,
        at=at,
    )
    if timeline is None:
        return SAFE
    if _uses_before_load(timeline):
        return CLOBBER
    verdict = SAFE
    for _register, conflicts in _overwrites_live_register(
        timeline
    ).items():
        for load_time, still_read in conflicts:
            if any(
                read_time > load_time for read_time in still_read
            ):
                return CLOBBER
            verdict = IN_PLACE
    return verdict


def reload_anchor(theta, operand, group, buffers, distance):
    """Earliest legal reload position, or the end of an invariant pass."""
    found = reload_positions(
        theta,
        operand,
        group,
        buffers,
        distance,
    )
    if found is not None:
        return found
    extents = {
        axis.name: int(axis.extent.constant_value)
        for axis in theta.inner_axes()
    }
    invariant = {
        axis.name for axis in theta.inner_axes()
    } - set(geometry.varying_axes(theta, operand))
    at = {
        name: extents[name] - 1
        for name in invariant
        if max(1, extents.get(name, 1)) > 1
    }
    if not at or register_reuse_verdict(
        theta,
        operand,
        group,
        buffers,
        distance,
        at=at,
    ) == CLOBBER:
        return None
    return {None: at}


def ring_turns(theta, operand, buffers) -> int:
    """Trips before this register ring returns to its entry phase."""
    period = max(1, ring_positions(theta, operand))
    return max(1, int(buffers) // gcd(int(buffers), period))


def reload_positions(theta, operand, group, buffers, distance):
    """Reload anchors following the last read of each overwritten value."""
    timeline = _register_timeline(
        theta,
        operand,
        group,
        buffers,
        distance,
    )
    if timeline is None:
        return {}
    steps = timeline.steps
    steps_per_trip = timeline.steps_per_trip
    horizon = (
        min(
            TRIPS_WALKED,
            ring_turns(theta, operand, buffers) + 1,
        )
        * steps_per_trip
    )

    after = {}
    for register, conflicts in _overwrites_live_register(
        timeline
    ).items():
        for _load_time, still_read in conflicts:
            last_read = still_read[-1]
            if last_read >= horizon:
                return None
            after[register] = dict(steps[last_read % steps_per_trip])

    invariant_axes = (
        {
            axis.name for axis in theta.inner_axes()
        }
        - set(geometry.varying_axes(theta, operand))
    ) | set(geometry.read_coverage(theta, operand) or {})
    at = {}
    for name in invariant_axes:
        values = {
            coord[name] for coord in after.values() if name in coord
        }
        if len(values) > 1:
            return None
        if values:
            at[name] = next(iter(values))

    if at and register_reuse_verdict(
        theta,
        operand,
        group,
        buffers,
        distance,
        at=at,
    ) == CLOBBER:
        return None
    return after


# --- ring depths and refusals ---------------------------------------------------------------


def _all_varying_coords(theta, varying):
    axes = [
        axis for axis in theta.inner_axes() if axis.name in varying
    ]
    names = [axis.name for axis in axes]
    return [
        dict(zip(names, values))
        for values in cartesian_product(
            *[
                range(max(1, int(axis.extent.constant_value)))
                for axis in axes
            ]
        )
    ]


def preload_leaders(theta, operand):
    """Distinct physical tiles the prologue can warm, in issue order.

    One merged read carries a whole band of tiles, so only the leader of each carrier names
    a read the warm-up can issue.
    """
    varying = set(geometry.presence(theta, operand))
    if not varying:
        return []
    read = operand.trajectory.fragment_fill
    coverage = getattr(read, "coverage", None) if read is not None else None
    factors = geometry.coverage_factors(theta, operand, coverage)
    merged = {name for name, _extent in geometry.coverage_candidate_axes(theta, operand)}
    leaders, seen = [], set()
    for coord in _all_varying_coords(theta, varying):
        if not all(
            int(coord.get(axis, 0)) % max(1, int(factor)) == 0
            for axis, factor in factors.items()
        ):
            continue
        carrier = geometry.coverage_carrier_of(theta, operand, coverage, coord)
        if carrier is not None:
            key = (carrier,) + tuple(
                sorted(
                    (name, int(value))
                    for name, value in coord.items()
                    if name not in merged
                )
            )
            if key in seen:
                continue
            seen.add(key)
        leaders.append(coord)
    return leaders


BAND_EMPTY = "band-empty"
CAPACITY = "capacity"
ASSIGNMENT = "assignment"
WALK = "walk"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class PrefetchRefusal:
    """Why one group could not realize the selected operand lead."""

    operand: str
    group: str
    requested: int
    derived: int
    reason: str
    values: dict

    def __getitem__(self, index):
        return (
            self.operand,
            self.group,
            self.requested,
            self.derived,
            self.reason,
            self.values,
        )[index]


def rap_resident_register_buffers(theta, operand) -> int:
    """Register buffer count (VA) for one RAP-resident operand: `ring_period * R`."""
    return geometry.ring_period(theta, operand) * max(
        1, int(theta.rap_resident_ktiles)
    )


def group_register_buffers(theta, operand, group) -> int:
    """Register buffers (VA) selected for one fragment group."""
    if operand.name in theta.rap_resident_operands():
        return rap_resident_register_buffers(theta, operand)
    read = operand.trajectory.fragment_fill
    if read is not None and not geometry.presence_axes(
        theta,
        operand,
        hop=read,
    ):
        return 1
    rate = geometry.group_fan_reloads(theta, operand, group)
    distance = selected_distance(theta, operand)
    covered = read is not None and read.coverage is not None
    floor = max(
        group_live_peak(theta, operand, group),
        (
            1
            if covered and not distance
            else group_reuse_floor(theta, operand, group)
        ),
    )
    prefetch = group_live_peak(
        theta,
        operand,
        group,
        off=distance,
    )
    choice = operand.fragment.policy_of(group)
    if choice == "inplace":
        return floor
    if isinstance(choice, int):
        return max(floor, choice)
    if choice == "unroll":
        return max(floor, prefetch, rate)
    if choice == "pipeline":
        need = max(floor, prefetch)
        if geometry.reloads_whole_set(theta, operand):
            return need
        return next(
            (
                buffers
                for buffers in range(need, rate + 1)
                if rate % buffers == 0
            ),
            rate,
        )
    return max(floor, prefetch)


@dataclass(frozen=True)
class BufferDepths:
    """Read-only view of placement-owned ring depths."""

    theta: object

    def get(self, operand, group, default=1):
        try:
            fragment = self.theta.op(operand).fragment
        except RuntimeError:
            return default
        return int(
            (fragment.ring_depths or {}).get(group, default)
        )

    def register_buffers(self, operand, group) -> int:
        """Register buffers (VA) of one group, at least one."""
        return max(1, self.get(operand, group))

    def groups_of(self, operand):
        try:
            fragment = self.theta.op(operand).fragment
        except RuntimeError:
            return {}
        return dict(fragment.ring_depths or {})

    def shared(self, operand, default=None):
        try:
            placement = self.theta.op(operand).trajectory.shared
        except RuntimeError:
            return default
        if placement is None:
            return default
        return int(placement.ring_depth)

    def __repr__(self):
        rows = []
        for operand in self.theta.operands:
            groups = self.groups_of(operand.name)
            if groups:
                rows.append(
                    "%s=[%s]"
                    % (
                        operand.name,
                        ", ".join(
                            "%s:%s" % item
                            for item in sorted(groups.items())
                        ),
                    )
                )
        return " | ".join(rows)


def derive_S(theta) -> BufferDepths:
    """Derive each fragment group's VA depth."""
    for operand in theta.operands:
        if operand.is_output:
            continue
        operand.fragment.ring_depths = {
            group: group_register_buffers(theta, operand, group)
            for group in operand.fragment.groups()
        }
    return BufferDepths(theta)


def build_S(theta):
    """Resolve placement-owned register and shared ring depths."""
    needs_depths = any(
        not operand.is_output
        and operand.fragment.ring_depths is None
        for operand in theta.operands
    )
    floor = (
        derive_S(theta)
        if needs_depths
        else BufferDepths(theta)
    )
    for operand in theta.operands:
        shared = operand.trajectory.shared
        if shared is not None and shared.ring_depth <= 0:
            shared.ring_depth = lds_buffers(theta, operand)
    return BufferDepths(theta), floor


# --- named views ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperandWalk:
    """Structural facts for one operand (walk geometry, not a schedule choice)."""

    prefetch_unit_positions: int  # U — walk-positions per prefetch-unit
    carrier_walk_step: int  # W — walk-positions per carrier (1 when M≤1)
    reload_span: int  # Span — walk-positions per reduction chunk
    concurrent_regions: int  # C — concurrent region multiplicity
    presence_axes: tuple
    coverage_factors: dict


@dataclass(frozen=True)
class GroupLead:
    """Per-group realization of one selected operand lead."""

    realized: int
    distance: int
    chunks_crossed: int
    refused: Optional[PrefetchRefusal]


@dataclass(frozen=True)
class OperandLead:
    """Requested, selected, and per-group realized local-read leads."""

    requested: int
    selected: int
    selected_distance: int
    selected_chunks_crossed: int
    groups: Mapping[str, GroupLead]


@dataclass(frozen=True)
class OperandRing:
    """Ring / buffer facts for one (operand, group)."""

    register_buffers: int  # VA — placed register buffers
    lds_buffers: Optional[int]  # S — LDS buffers
    period: int  # P — walk-positions per trip
    live_peak: int  # f(C, D) under today's group_live_peak defaults
    prefetch_live_peak: int
    reuse_floor: int
    selected_buffers: int  # VA the policy selected for this group
    trip_copies: int  # VA / gcd(VA, P) for this group


def solution_dials(kernel, shape):
    """PLR, CLR, VG, and VA for the two data operands, from an ``Order.axes`` walk.

    ``group_register_buffers`` places a ring after these dials are written. It
    answers a later question, so this function stays the dial authority.
    """

    def value(name, default=-1):
        result = kernel.get(name, default)
        if result is None:
            return int(default)
        try:
            return int(result)
        except (TypeError, ValueError):
            return int(default)

    axes = shape["axes"]
    extents = dict(axes)
    # THE LOOP ORDER IS THE AXIS GROUND TRUTH, so nothing here drops a tile axis it kept.
    # `theta.inner_axes()` is the same list; `stepping` is `theta.stepping_axes()`.
    walked = tuple(
        (name, extent)
        for name, extent in axes
        if name.endswith("i") or extent > 1
    )
    stepping = tuple(item for item in walked if item[1] > 1)
    factor_axes = shape.get("factor_axes") or shape["regions"]
    all_regions = set(factor_axes["A"]) | set(factor_axes["B"])
    # A shape where nothing walks -- one K step over a 1x1 wave tile -- has no outer axis.
    # Every product below is then over an empty tuple, so the dials fall out degenerate.
    global_outer = next(
        (name[:1] for name, _extent in walked if name not in all_regions),
        walked[0][0][:1] if walked else "",
    )
    read_axes = {"A": frozenset(("M", "K")), "B": frozenset(("N", "K"))}
    requested_plr = max(0, value("PrefetchLocalRead", 0))
    scalar_clr = max(0, value("ClusterLocalRead", 0))
    from .theta import rap_resident_side
    rap_side = rap_resident_side(value("ReuseAcrossPersistent", 0))
    values = {}

    for side in ("A", "B"):
        roles = read_axes[side]
        regions = set(factor_axes[side])
        varying = tuple(
            (name, extent) for name, extent in walked if name[:1] in roles)
        role_modes = tuple(item for item in varying if item[0] not in regions) or varying
        # OUTER is a stepping question, INNER an indexing one; a role steps when ANY of its
        # axes does, the region factor `role_modes` strips included.
        role_steps = {}
        for name, extent in varying:
            role_steps[name[:1]] = role_steps.get(name[:1], 1) * max(1, extent)
        outer_role = next(
            (name[:1] for name, _extent in role_modes if role_steps.get(name[:1], 1) > 1), "")
        inner_role = role_modes[-1][0][:1] if role_modes else ""
        # A side with no walked role never re-reads, whatever the global outer is.
        reloads = bool(outer_role) and outer_role != global_outer
        original_unit = tuple(
            item for item in varying if item[0][:1] == inner_role)
        unit_modes = tuple(item for item in original_unit if item[0] not in regions)
        unit = geometry.product(extent for _name, extent in unit_modes)
        original_tiles = geometry.product(
            extent for _name, extent in original_unit)
        split_unit = max(1, original_tiles // max(1, unit))

        vg_name, va_name = "VgprGroup" + side, "VgprAlloc" + side
        explicit_va = value(va_name) != -1
        vg = max(1, value(vg_name, 1))
        if not geometry.group_divides_unit(unit, vg):
            raise RuntimeError(
                "VgprGroup%s=%d does not divide %s's %d-tile prefetch unit"
                % (side, vg, side, unit))

        # THE PROLOGUE CAN WARM ONE TRIP, so the lead is at most the grouped units in it:
        # every tile the operand walks, factor axes included, over the tiles one grouped unit
        # holds. `_preload_cap` is this bound on the built theta.
        cap = max(1, geometry.product(extent for _name, extent in varying) * vg // max(1, unit))
        plr_name = "PrefetchLocalRead" + side
        plr = value(plr_name)
        if plr == -1:
            plr = min(requested_plr, cap)
        elif plr > cap:
            raise RuntimeError(
                "%s=%d exceeds %d, the most %s can run ahead"
                % (plr_name, plr, cap, side))

        clr_name = "ClusterLocalRead" + side
        clr = value(clr_name)
        auto_clr = clr == -1
        if auto_clr:
            clr = 0 if explicit_va else scalar_clr
        if reloads and auto_clr and not explicit_va:
            clr = 1
        # One buffer per prefetch unit of the trip is the ring CLR=1 derives, so a VA stated at
        # that size is CLR=1.
        resident_tiles = geometry.product(extent for _name, extent in varying)
        if (auto_clr and explicit_va and resident_tiles % unit == 0
                and value(va_name) == max(1, resident_tiles // unit * vg)):
            clr = 1
        if side == rap_side:
            # ReuseAcrossPersistent holds the full K, which is what CLR=1 states.
            if not auto_clr and clr != 1:
                raise RuntimeError(
                    "ReuseAcrossPersistent holds all of %s, which is %s=1; got %d"
                    % (side, clr_name, clr))
            clr = 1

        va = value(va_name)
        if va == -1:
            rotation = varying if reloads else tuple(
                item for item in varying if item[0][:1] != outer_role)
            summation = tuple(item for item in varying if item[0][:1] == "K")
            enumerator = tuple(
                item for item in varying if item[0][:1] == outer_role)
            unpacked = geometry.product(
                extent for name, extent in unit_modes
                if name not in {mode for mode, _extent in rotation})
            level = next(
                (name for name, _extent in stepping if name not in all_regions),
                None,
            )
            reduction_ring = tuple(
                item for item in rotation if item[0][:1] == "K"
            ) if level and level.startswith("K") and unpacked > 1 else ()
            ring = reduction_ring or (summation if reloads else enumerator)
            if not reloads and not reduction_ring:
                # VA is sized against `geometry.ring_axes` -- the varying modes the unit does
                # not index.  The enumerator is the unit itself once the free axes are all
                # degenerate, and buying buffers for it would ring on a single position.
                unit_names = {name for name, _extent in unit_modes}
                ring = tuple(item for item in ring if item[0] not in unit_names)
            rotation_regions = regions & {name for name, _extent in rotation}
            positions = max(
                1,
                geometry.product(
                    extent for name, extent in ring
                    if name not in rotation_regions
                ),
            )
            if clr == 0:
                if split_unit > 1 or vg > 1:
                    va = plr + 1
                else:
                    read_instances = kernel.get("ReadInstances") or {}
                    folded = int(read_instances.get(side, 1) or 1) > 1
                    broadcast_role = "N" if side == "A" else "M"
                    positions_by_name = {
                        name: index for index, (name, _extent) in enumerate(walked)
                    }
                    ring_at = [positions_by_name[name] for name, _extent in ring]
                    unit_at = [positions_by_name[name] for name, _extent in unit_modes]
                    # Only a STEPPING broadcast axis separates the two ends.
                    folded_across_broadcast = folded and ring_at and unit_at and any(
                        min(ring_at) < index < max(unit_at)
                        for index, (name, extent) in enumerate(walked)
                        if name[:1] == broadcast_role and extent > 1
                    )
                    floor = positions if folded_across_broadcast else 1
                    want = max(plr + 1, floor)
                    va = next(
                        (width for width in range(want, positions + 1)
                         if positions % width == 0),
                        positions,
                    )
            else:
                if resident_tiles % unit:
                    raise RuntimeError(
                        "%s's %d resident tiles do not divide into %d-tile "
                        "prefetch units" % (side, resident_tiles, unit))
                va = max(1, resident_tiles // unit * vg)
        if va < 1:
            raise RuntimeError("%s=%d must be positive" % (va_name, va))

        values[side] = (max(0, plr), max(0, clr), vg, int(va), explicit_va)

    if not values:
        return None
    return {
        "operands": values,
        "PrefetchLocalRead": max(value[0] for value in values.values()),
        "ClusterLocalRead": min(value[1] for value in values.values()),
    }


class QuantityTable:
    """The named quantities of one ``(theta, depths)`` pair.

    ``selected_lead`` is L before any cap; ``realized_lead`` applies register capacity and LDS
    staging.  The operand-level cap is group independent, so a group's realized lead differs
    from its siblings only by the refusal it reports.
    """

    @staticmethod
    def validate_register_depths(theta, kernel):
        """Reject a stated ring that cannot hold the prefetch it was given."""
        from .adapter import _validate_register_depths
        _validate_register_depths(theta, kernel)

    @staticmethod
    def solution_dials(kernel, shape):
        """The PLR/CLR/VG/VA dials of one ``Order.axes`` walk. See ``solution_dials``."""
        return solution_dials(kernel, shape)

    def __init__(self, theta, depths=None):
        self.theta = theta
        self.depths = build_S(theta)[0] if depths is None else depths
        self._selected = {}
        self._capped = {}

    def selected_lead(self, op) -> int:
        """L — requested lead after the whole-set staging rule, before register/staging caps."""
        if op.name not in self._selected:
            self._selected[op.name] = requested_read_ahead(self.theta, op)
        return self._selected[op.name]

    def realized_lead(self, op, prefetch_units) -> int:
        """L realized — `prefetch_units` capped by register capacity and LDS staging."""
        return min(max(0, int(prefetch_units)), self._cap(op))

    def _cap(self, op) -> int:
        if op.name not in self._capped:
            self._capped[op.name] = requested_read_ahead(self.theta, op, self.depths)
        return self._capped[op.name]

    @property
    def read_ahead_prefetch_units(self) -> int:
        """The deepest selected lead among operands that read from shared memory."""
        return max(
            (
                self.selected_lead(op)
                for op in self.theta.operands
                if op.trajectory.shared_read is not None
            ),
            default=0,
        )

    def register_buffers(self, op, group) -> int:
        """Register buffers (VA) of one group."""
        return self.depths.register_buffers(op.name, group)

    def geometry(self, op) -> OperandWalk:
        coverage = None
        read = op.trajectory.fragment_fill
        if read is not None:
            coverage = getattr(read, "coverage", None)
        modes = geometry.reload_modes(self.theta, op)
        _strides, span = geometry.axis_strides(self.theta, modes)
        return OperandWalk(
            prefetch_unit_positions=geometry.group_prefetch_unit_positions(self.theta, op),
            carrier_walk_step=geometry.carrier_walk_step(self.theta, op),
            reload_span=int(span),
            concurrent_regions=concurrent_regions(self.theta, op),
            presence_axes=tuple(m.name for m in geometry.presence_axes(self.theta, op)),
            coverage_factors=dict(geometry.coverage_factors(self.theta, op, coverage)),
        )

    def lead(self, op) -> OperandLead:
        selected = self.selected_lead(op)
        prefetch_units = self.realized_lead(op, selected)
        distance = prefetch_distance_for(self.theta, op, prefetch_units)
        crossed = chunks_crossed(self.theta, op, prefetch_units)
        groups = op.fragment.groups() if op.fragment is not None else ()
        return OperandLead(
            requested=int(_raw_read_ahead(self.theta, op)),
            selected=int(selected),
            selected_distance=int(prefetch_distance_for(self.theta, op, selected)),
            selected_chunks_crossed=int(chunks_crossed(self.theta, op, selected)),
            groups={
                group: GroupLead(
                    realized=int(prefetch_units),
                    distance=int(distance),
                    chunks_crossed=int(crossed),
                    refused=self.refusal(op, group, selected),
                )
                for group in groups
            },
        )

    def ring(self, op, group) -> OperandRing:
        buffers = self.register_buffers(op, group)
        prefetch_units = self.realized_lead(op, self.selected_lead(op))
        return OperandRing(
            register_buffers=buffers,
            lds_buffers=lds_buffers(self.theta, op) if op.trajectory.shared is not None else None,
            period=int(ring_positions(self.theta, op)),
            live_peak=group_live_peak(self.theta, op, group),
            prefetch_live_peak=group_live_peak(
                self.theta,
                op,
                group,
                post_war=False,
                off=prefetch_distance_for(self.theta, op, prefetch_units),
            ),
            reuse_floor=group_reuse_floor(self.theta, op, group),
            selected_buffers=group_register_buffers(self.theta, op, group),
            trip_copies=ring_turns(self.theta, op, buffers),
        )

    def steady_copy_count(self) -> int:
        """N_copy — lcm over groups of VA/gcd(VA,P)."""
        return int(ring_trip_copies(self.theta, self.depths))

    def copy_must_lead(self, op) -> bool:
        """Whether the shared copy precedes this trip's reads: X ≥ 1, copy at X, a free buffer."""
        outer = self.theta.summation_chunk_name()
        if outer is None:
            return False
        crossed = chunks_crossed(
            self.theta, op, self.realized_lead(op, self.selected_lead(op))
        ) if op.fragment.groups() else 0
        copy_offset = self.theta.off_at(op.name, TENSOR_LOAD, outer)
        return copy_leads_read(copy_offset, crossed, lds_buffers(self.theta, op))

    def copy_first_operands(self) -> frozenset:
        """Operands whose shared copy must precede this trip's reads."""
        return frozenset(
            op.name
            for op in self.theta.operands
            if op.trajectory.shared is not None and self.copy_must_lead(op)
        )

    def readahead_shift(self, op, prefetch_units, groups=None, split_axes=()):
        """`(D, strides, span, extents)` of the realized lead `prefetch_units` over `groups`."""
        theta = self.theta
        extents = geometry.transfer_extents(theta, op)
        modes = set(geometry.reload_modes(theta, op)) | set(split_axes or ())
        strides, reload_span = geometry.axis_strides(theta, modes, extents)
        selected = op.fragment.groups() if groups is None else tuple(groups)
        realized = self.realized_lead(op, prefetch_units) if selected else 0
        return prefetch_distance_for(theta, op, realized), strides, reload_span, extents

    def loads_in_place(self, op, prefetch_units=None, group=None) -> bool:
        """Whether the realized refill returns to its source register slot."""
        groups = (group,) if group is not None else None
        shift, *_ = self.readahead_shift(
            op, self.selected_lead(op) if prefetch_units is None else prefetch_units, groups
        )
        unit = geometry.group_register_positions(self.theta, op)
        return bool(shift) and all(
            shift % max(1, unit * self.register_buffers(op, g)) == 0
            for g in groups or op.fragment.groups()
        )

    def read_placement(self, op, prefetch_units=0, groups=None, split_axes=()):
        """`(buffers, source_buffer)` of the register ring and its LDS source at this lead."""
        theta = self.theta
        shift, strides, reload_span, _extents = self.readahead_shift(
            op, prefetch_units, groups, split_axes
        )
        all_groups = op.fragment.groups()
        selected = (
            all_groups
            if groups is None
            else tuple(group for group in all_groups if group in groups)
        )
        slots = tuple(
            (
                group if len(all_groups) > 1 else "",
                geometry.ring_slot(
                    theta,
                    op,
                    group,
                    self.register_buffers(op, group),
                    advance=shift,
                    strides=strides,
                ),
            )
            for group in selected
        )
        src_slot = None
        if op.trajectory.shared_read is not None:
            outer = theta.summation_chunk_name()
            carried = geometry.position_terms(strides, geometry.read_coverage(theta, op))
            outer_axis = next(axis for axis in theta.ord if axis.name == outer)
            src_slot = (
                outer_axis + geometry._position(theta, carried, shift) // reload_span
            ) % max(1, self.depths.shared(op.name))
        return slots, src_slot

    def preloaded_tiles(self, op, prefetch_units):
        """Leading physical tiles covered by the realized operand prefetch."""
        if not prefetch_units or self.selected_lead(op) < 1:
            return []
        leaders = preload_leaders(self.theta, op)
        # The warm-up answers the lead the steady read was RETIMED by, not the one asked for:
        # warming a position the loop refills anyway is a read nobody waits for.
        count = (self.realized_lead(op, prefetch_units)
                 * geometry.group_prefetch_unit_positions(self.theta, op))
        return leaders[: min(len(leaders), count)]

    def refusal(self, op, group, prefetch_units):
        """Describe the first depth of `prefetch_units` that `group` did not realize, or None."""
        if not prefetch_units:
            return None
        theta = self.theta
        derived = self.realized_lead(op, prefetch_units)
        if derived >= prefetch_units:
            return None
        buffers = self.register_buffers(op, group)
        refused = derived + 1

        def refusal(reason, **values):
            return PrefetchRefusal(op.name, group, prefetch_units, derived, reason, values)

        if refused > min(prefetch_units, max(1, buffers - 1)):
            return refusal(
                BAND_EMPTY,
                depth=refused,
                buffers=buffers,
                rate=geometry.group_fan_reloads(theta, op, group),
                fan=geometry.broadcast_width(theta, op),
            )
        peak = group_live_peak(theta, op, group, off=refused)
        if peak > buffers:
            return refusal(CAPACITY, depth=refused, buffers=buffers, peak=peak)
        distance = prefetch_distance_for(theta, op, refused)
        clobbered = [
            other
            for other in op.fragment.groups()
            if register_reuse_verdict(
                theta, op, other, self.register_buffers(op, other), distance
            )
            == CLOBBER
        ]
        if clobbered:
            return refusal(
                ASSIGNMENT,
                depth=refused,
                buffers=buffers,
                distance=distance,
                groups=clobbered,
                fan=geometry.broadcast_width(theta, op),
            )
        positions, span = _read_walk(theta, op)
        if not all((position + distance) % span in positions for position in positions):
            return refusal(
                WALK, depth=refused, buffers=buffers, distance=distance, span=span,
                reads=len(positions),
            )
        return refusal(UNKNOWN, depth=refused, buffers=buffers)

    def refusals(self, prefetch_units=None):
        """Groups that did not realize `prefetch_units` (default: the operand's capped lead)."""
        output = []
        for op in self.theta.operands:
            if op.is_output:
                continue
            capped = self._cap(op)
            lead = capped if prefetch_units is None else min(max(0, int(prefetch_units)), capped)
            for group in op.fragment.groups():
                refusal = self.refusal(op, group, lead)
                if refusal is not None:
                    output.append(refusal)
        return tuple(output)

    def as_mapping(self, op) -> Mapping[str, Any]:
        """Flat diagnostic mapping with selected and realized leads kept distinct."""
        g = self.geometry(op)
        lead = self.lead(op)
        groups = (
            tuple(op.fragment.groups())
            if op.fragment is not None
            else ()
        )
        rings = {group: self.ring(op, group) for group in groups}
        return {
            "L_requested": lead.requested,
            "L_selected": lead.selected,
            "L_realized": {
                group: value.realized
                for group, value in lead.groups.items()
            },
            "U": g.prefetch_unit_positions,
            "W": g.carrier_walk_step,
            "D_selected": lead.selected_distance,
            "D_realized": {
                group: value.distance
                for group, value in lead.groups.items()
            },
            "Span": g.reload_span,
            "X_selected": lead.selected_chunks_crossed,
            "X_realized": {
                group: value.chunks_crossed
                for group, value in lead.groups.items()
            },
            "C": g.concurrent_regions,
            "S": next((r.lds_buffers for r in rings.values()), None),
            "VA": {group: r.register_buffers for group, r in rings.items()},
            "P": {group: r.period for group, r in rings.items()},
            "live_peak": {group: r.live_peak for group, r in rings.items()},
            "live_peak_prefetch": {
                group: r.prefetch_live_peak
                for group, r in rings.items()
            },
            "reuse_floor": {group: r.reuse_floor for group, r in rings.items()},
            "selected_buffers": {
                group: r.selected_buffers for group, r in rings.items()
            },
            "refusal": {
                group: value.refused
                for group, value in lead.groups.items()
            },
            "N_copy": self.steady_copy_count(),
            "copy_first": self.copy_must_lead(op),
            "inplace": self.loads_in_place(op),
            "inplace_by_group": {
                group: self.loads_in_place(op, group=group)
                for group in groups
            },
        }
