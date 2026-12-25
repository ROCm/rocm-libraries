# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Pure operand geometry: coverage, strides, presence, carriers, and ring addressing."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product as _iproduct
from math import ceil

from .loopir import REGISTER, TENSOR_LOAD, Axis, Expr


@dataclass(frozen=True)
class TransferCoverage:
    """Target mapping from logical tiles to one instruction's members."""

    carrier: Expr
    slot: Expr
    # The sub-agent digit of the tile index: `agents` partners `stride` tiles apart. Only a
    # stride above 1 moves a carrier off a contiguous run, so the leader is no longer `% merged`.
    agents: int = 0
    stride: int = 1

    def __post_init__(self):
        # The tile axis is a fact about two frozen expressions, so it is settled here rather
        # than re-derived on every carrier_of/slot_of.
        axes = self.carrier.free_axes() | self.slot.free_axes()
        if len(axes) != 1:
            raise RuntimeError("transfer coverage must use exactly one tile axis")
        object.__setattr__(self, "_tile_axis", next(iter(axes)))

    def _axis(self):
        return self._tile_axis

    def carrier_of(self, term: int, env=None) -> int:
        return self.carrier.evaluate({**dict(env or {}), self._tile_axis: term})

    def slot_of(self, term: int, env=None) -> int:
        return self.slot.evaluate({**dict(env or {}), self._tile_axis: term})

    def group(self, term: int, extent: int, env=None) -> tuple:
        base = dict(env or {})
        axis, carrier_expr = self._tile_axis, self.carrier
        carrier = carrier_expr.evaluate({**base, axis: term})
        return tuple(
            unit for unit in range(max(1, extent))
            if carrier_expr.evaluate({**base, axis: unit}) == carrier
        )

    def regs(self, term: int, extent: int, env=None) -> int:
        return len({
            self.slot_of(unit, env)
            for unit in self.group(term, extent, env)
        })


def _position(theta, terms, add=0):
    value = Expr.constant(int(add))
    for name, coefficient, divisor in terms:
        axis = name if isinstance(name, Axis) else next(
            item for item in theta.ord if item.name == name
        )
        value = value + int(coefficient) * (
            axis // max(1, int(divisor))
        )
    return value


# --- tile and register arithmetic ------------------------------------------------------------

def _inner_axes(theta):
    return [
        (axis.name, int(axis.extent.constant_value))
        for axis in theta.inner_axes()
    ]


def broadcast_axes(theta, operand) -> set:
    """The intra-iteration loop axes this operand is constant over (does NOT depend on).

    An operand's OWN region axes are axes it varies over -- a scale carries its parent's split
    axis and changes with it, so riding a fused walk does not make it constant over that axis.
    """
    return set(theta.geometry(operand).broadcast)


def coverage_candidate_axes(theta, operand):
    bcast = broadcast_axes(theta, operand)
    summation = {axis.name for axis in summation_axes(theta)}
    return [
        (axis.name, max(1, int(axis.extent.constant_value)))
        for axis in theta.inner_axes()
        if axis.name not in bcast and axis.name not in summation
    ]


def derive_transfer_coverage(movement):
    """Build coverage from instruction grouping and agent distribution."""
    merged = max(1, int(getattr(movement, "instances_per_instruction", 1) or 1))
    agents = int(getattr(movement, "agent_group_size", 0) or 0)
    stride = max(1, int(getattr(movement, "coverage_stride", 1) or 1))
    if merged <= 1 and not agents:
        return None
    tile = Axis("tile", 0)
    carrier = tile // merged
    if agents > 1:
        if merged % agents:
            return None
        slot = (tile // agents) % (merged // agents)
        if stride > 1:
            # The partner is `stride` tiles away, not adjacent, so the carrier is the COMPACTED
            # index with the agent digit removed -- `group*stride + tile%stride`.
            per = merged // agents
            compact = (tile // (agents * stride)) * stride + tile % stride
            carrier, slot = compact // per, compact % per
    else:
        slot = tile % merged
    return TransferCoverage(carrier=carrier, slot=slot, agents=agents, stride=stride)

def coverage_factors(theta, operand, coverage) -> dict:
    """The settled factors for this coverage; `Theta` derived them once, at construction."""
    if coverage is None:
        return {}
    return theta.coverage_factors(operand, coverage)


def derive_coverage_factors(theta, operand, coverage) -> dict:
    if coverage is None:
        return {}
    axes = coverage_candidate_axes(theta, operand)
    stride, total = {}, 1
    for name, extents in reversed(axes):
        stride[name] = total
        total *= extents
    # One carrier per tile, and the same vector answers every candidate factor below.
    carriers = [coverage.carrier_of(tile) for tile in range(total)]
    out = {}
    for name, extents in axes:
        if extents <= 1:
            continue  # a degenerate axis is spanned by everything; say nothing
        step = stride[name]
        best = 1
        for factor in range(2, extents + 1):
            if extents % factor:
                continue  # only a uniform coverage -- regularity, no ragged group
            if all(carriers[tile - ((tile // step) % factor) * step] == carriers[tile]
                   for tile in range(total)):
                best = factor
        if best > 1:
            out[name] = best
    return out


def coverage_members(coverage, flat, merged):
    """The flat indices sharing `flat`'s carrier -- ARITHMETIC, so an Expr answers like an int.

    A carrier is a contiguous run only while the sub-agent partner is adjacent. At stride `s`
    the group is `agents` runs of `merged // agents`, `s` apart, based at the tile's own run.
    """
    agents = max(1, int(getattr(coverage, "agents", 0) or 1))
    stride = max(1, int(getattr(coverage, "stride", 1) or 1))
    if agents <= 1 or stride <= 1:
        base = flat - flat % merged
        return [base + offset for offset in range(merged)]
    per = max(1, merged // agents)
    base = (flat // (agents * stride)) * (agents * stride) + ((flat % stride) // per) * per
    return [base + partner * stride + offset
            for partner in range(agents) for offset in range(per)]


def coverage_tile_group(theta, operand, coverage, tile) -> tuple:
    """The index tuples of the tiles ONE instruction of a per-lane hop fills.

    The merge groups tiles by CARRIER, an expression on the flat tile index, so it answers
    whatever digits the nest is cut into; per axis it answers only while a group lines up
    with one.
    """
    axes = coverage_candidate_axes(theta, operand)
    positions = {axis.name: index for index, axis in enumerate(tile.operand.axes)}
    if coverage is None or not axes or any(name not in positions for name, _e in axes):
        return (tuple(tile.indices),)
    stride, total = {}, 1
    for name, extent in reversed(axes):
        stride[name] = total
        total *= extent
    merged = len(coverage.group(0, total))
    if merged <= 1:
        return (tuple(tile.indices),)
    flat = None
    for name, _extent in axes:
        term = stride[name] * tile.indices[positions[name]]
        flat = term if flat is None else flat + term
    members = coverage_members(coverage, flat, merged)
    group = []
    for member in members:
        indices = list(tile.indices)
        for name, extent in axes:
            indices[positions[name]] = (member // stride[name]) % extent
        group.append(tuple(indices))
    return tuple(group)


def coverage_leader_expr(theta, operand, coverage, axis_by_name, named=1):
    """`flat % merged` -- zero exactly at the tile that ISSUES its carrier group's instruction.

    `named` is how much of the merge the per-axis factors already state; when they state all of
    it their own `axis % factor` guards are the same condition and this returns None.
    """
    axes = coverage_candidate_axes(theta, operand)
    if coverage is None or not axes or any(name not in axis_by_name for name, _e in axes):
        return None
    stride, total = {}, 1
    for name, extent in reversed(axes):
        stride[name] = total
        total *= extent
    merged = len(coverage.group(0, total))
    if merged <= 1 or int(named) >= merged:
        return None
    flat = None
    for name, _extent in axes:
        term = stride[name] * axis_by_name[name]
        flat = term if flat is None else flat + term
    if int(coverage.stride or 1) > 1 and int(coverage.agents or 0) > 1:
        # A strided carrier is not a run, so `% merged` names the wrong tiles. What the per-axis
        # factors cannot state is the AGENT digit: only its zero issues the instruction.
        return (flat % (int(coverage.agents) * int(coverage.stride))) // int(coverage.stride)
    return flat % merged


def coverage_carrier_of(theta, operand, coverage, coordinate):
    """The carrier group of `coordinate`, or None when theta supplied no merge.

    `coverage_leader_expr`'s expression, evaluated.
    """
    axes = coverage_candidate_axes(theta, operand)
    if coverage is None or not axes:
        return None
    stride, total = {}, 1
    for name, extent in reversed(axes):
        stride[name] = total
        total *= extent
    flat = sum(stride[name] * int(coordinate.get(name, 0)) for name, _e in axes)
    return coverage.carrier_of(flat % max(1, total))


def coverage_axes(theta, operand, coverage) -> set:
    """The intra-iteration axes ONE instruction of a per-lane hop spans whole."""
    extents = dict(coverage_candidate_axes(theta, operand))
    return {name for name, factor in coverage_factors(theta, operand, coverage).items()
            if factor >= extents.get(name, 0)}


def transfer_broadcast(theta, operand, hop) -> set:
    inner = [name for name, _ext in _inner_axes(theta)]
    if not hop.is_bulk:
        return broadcast_axes(theta, operand) | coverage_axes(theta, operand, hop.coverage)
    present = ({rm for rm in getattr(operand, "region_axes", ()) if rm in inner}
               if max(1, getattr(operand, "split", 1)) > 1 else set())
    return {name for name in inner if name not in present}


def transfer_coverage(theta, operand, hop) -> dict:
    if hop is None or getattr(hop, "is_bulk", False):
        return {}
    extents = dict(coverage_candidate_axes(theta, operand))
    return {name: factor
            for name, factor in coverage_factors(theta, operand, hop.coverage).items()
            if 1 < factor < extents.get(name, 0)}


# ===========================================================================

def free_tiles(theta, operand) -> int:
    exts = [int(axis.extent.constant_value) for axis in free_axes(theta, operand)]
    return max(1, product(exts)) if exts else 1


def k_substeps(depth_u, mi_k, inner_unroll=1, local_split_u=1) -> int:
    """K substeps one iteration holds: ``DepthU // LocalSplitU // MI_K``, times ``InnerUnroll``.

    This is the count the nest is built from. ``k_tiles`` reads it back as the
    product of the summation extents.  LocalSplitU hands each group its own
    slice of the chunk, so a group walks that much and not the whole DepthU --
    the same division ``Solution`` makes for ``LoopIters``.
    """
    return max(1, int(depth_u) // max(1, int(local_split_u or 1)) // int(mi_k)) \
        * max(1, int(inner_unroll or 1))


def k_tiles(theta) -> int:
    exts = [int(axis.extent.constant_value) for axis in summation_axes(theta)]
    return max(1, product(exts)) if exts else 1


def summation_tiles(theta, operand) -> int:
    summation = {axis.name for axis in summation_axes(theta)}
    exts = [
        int(axis.extent.constant_value)
        for axis in presence_axes(theta, operand)
        if axis.name in summation
    ]
    return max(1, product(exts)) if exts else 1


def presence_tiles(theta, operand) -> int:
    exts = [
        int(axis.extent.constant_value)
        for axis in presence_axes(theta, operand)
    ]
    return max(1, product(exts)) if exts else 1


def wmma_grid(theta) -> tuple:
    inputs = [operand for operand in theta.operands
              if operand.is_input and any(hop.dst is REGISTER for hop in operand.movements)]
    f0 = free_tiles(theta, inputs[0]) if len(inputs) > 0 else 1
    f1 = free_tiles(theta, inputs[1]) if len(inputs) > 1 else 1
    return (f0, f1, k_tiles(theta))


# ===========================================================================

def frag_regs(theta, operand) -> int:
    elems = max(1, operand.frag_elems)
    if theta.reg_bytes % max(1, operand.elem_bytes) == 0:
        scale = theta.reg_bytes // operand.elem_bytes  # elements per register
        return max(1, recast_count(elems, scale))  # ceil(elems/scale); was recast+coshape
    return max(1, -(-elems * operand.elem_bytes // theta.reg_bytes))  # ceil, sub-register elems


# ---  ------------------------------------------------------------------------------------------------

def _inner_steps(theta):
    axes = theta.inner_axes()
    ranges = [
        [
            (axis.name, value)
            for value in range(int(axis.extent.constant_value))
        ]
        for axis in axes
    ]
    return [dict(c) for c in _iproduct(*ranges)] if ranges else [dict()]


def readahead_level(theta):
    """The shared read-ahead level of this loop nest."""
    return theta.readahead_level()


def unit_enumerator_modes(theta, operand):
    """Factor modes of the logical axis that enumerates successive units."""
    return list(theta.geometry(operand).unit_enumerator)


def original_prefetch_unit_modes(theta, operand):
    """All factors of the operand's innermost logical axis, including region factors."""
    return list(theta.geometry(operand).original_prefetch)


def prefetch_unit_modes(theta, operand):
    """The per-region prefetch unit before register grouping, WIDENED TO COVER ONE READ.

    A FOLD IS INDIVISIBLE: one instruction lands every tile of a merged read, so a unit narrower
    than the fold states a slot no read can fill without running into the next one.  The unit
    therefore grows outward along the walk until it holds a whole read.

    This is why A and B never needed it: one of their tiles already takes several `ds_read`s at
    the widest load, so a fold can never outgrow the unit.  An MX scale tile is SMALLER than the
    load, so a read necessarily folds several of them.
    """
    geometry = theta.geometry(operand)
    unit = list(geometry.prefetch_unit)
    merge = read_merge(theta, operand)
    if merge <= 1 or product(extent for _name, extent in unit) >= merge:
        return unit
    # `original_prefetch` is the same walk with the factor axes put back, outermost first; take
    # the shortest suffix that covers the read.  Ragged is fine -- a fold that reaches past the
    # unit is still one read landing in one buffer, which `carrier_capacity` rounds up.
    original = list(geometry.original_prefetch)
    tiles, widened = 1, []
    for name, extent in reversed(original):
        widened.insert(0, (name, extent))
        tiles *= max(1, extent)
        if tiles >= merge and not {n for n, _e in unit} - {n for n, _e in widened}:
            return widened
    return original or unit


def read_merge(theta, operand) -> int:
    """Tiles ONE merged read fills -- the carrier granule, 1 when nothing is merged."""
    hop = operand.trajectory.shared_read
    coverage = getattr(hop, "coverage", None) if hop is not None else None
    if coverage is None:
        return 1
    total = product(extent for _name, extent in coverage_candidate_axes(theta, operand))
    return max(1, len(coverage.group(0, max(1, total))))


def carrier_of_tile(theta, operand, flat) -> int:
    """The dense index of the read that fills `flat` -- `flat` itself when nothing is merged."""
    hop = operand.trajectory.shared_read
    coverage = getattr(hop, "coverage", None) if hop is not None else None
    return int(flat) if coverage is None else int(coverage.carrier_of(int(flat)))


def flat_tile_strides(theta, operand) -> tuple:
    """`(stride per candidate axis, total tiles)` -- the index `coverage` is written on."""
    stride, total = {}, 1
    for name, extent in reversed(coverage_candidate_axes(theta, operand)):
        stride[name] = total
        total *= extent
    return stride, total


def flat_tile_index(theta, operand, at) -> int:
    """The coordinate's position in the flat tile walk."""
    stride, _total = flat_tile_strides(theta, operand)
    return sum(value * int(dict(at).get(name, 0) or 0) for name, value in stride.items())


def carrier_registers(theta, operand) -> int:
    """Registers ONE carrier occupies -- its merged tiles, less the ones a partner agent holds."""
    agents = max(1, int(getattr(operand.fragment, "agent_group_size", 0) or 1))
    return max(1, read_merge(theta, operand) // agents)


def unit_free_modes(theta, operand) -> list:
    """The FREE part of this operand's prefetch unit.

    Empty means the unit is a REDUCTION step: the whole free walk then sits inside one slot,
    because the reads cover it, and the ring is left to count generations.
    """
    free = dict(coverage_candidate_axes(theta, operand))
    return [(name, extent)
            for name, extent in prefetch_unit_modes(theta, operand) if name in free]


def carrier_slot_tiles(theta, operand) -> int:
    """Free-walk tiles ONE ring slot holds.

    A slot is one prefetch unit.  When that unit is a REDUCTION step the ring spends its depth on
    generations and the whole free walk sits inside the slot; when it is a free axis the ring
    spends its depth on the rest of that walk and the slot keeps only the unit's own free part.
    """
    unit = unit_free_modes(theta, operand)
    if not unit:
        return max(1, flat_tile_strides(theta, operand)[1])
    names = {name for name, _extent in unit}
    tiles = product(extent for _name, extent in unit)
    if grouping_mode_name(theta, operand) in names:
        tiles //= max(1, len(operand.fragment.groups()))
    split = vgpr_group_axis(theta, operand)
    if split is not None and split[0] in names:
        tiles //= max(1, int(split[1]))
    return max(1, tiles)


def carrier_slot_capacity(theta, operand) -> int:
    """Carriers the slot's OWN free tiles fall into -- the finest slot the prefetch unit states.

    Ceiling because the last carrier may reach past them: a ragged fold is still one read and
    still lands in one buffer.
    """
    return max(1, -(-carrier_slot_tiles(theta, operand) // read_merge(theta, operand)))


def carrier_capacity(theta, operand) -> int:
    """Carriers ONE ring slot holds.

    A MERGED READ FILLS ONE BUFFER, so the slot boundary moves to the carrier it lands in.  The
    finest slot the prefetch unit states is the one to use, but only while it fits the ring the
    operand was GIVEN: `_set_register_depths` picks between that and the whole walk, and stores
    the choice, because a slot that moves the depth has changed the rotation and not the layout.
    """
    chosen = int(getattr(operand.fragment, "carrier_slot", 0) or 0)
    return chosen if chosen > 0 else carrier_slot_capacity(theta, operand)


def carrier_total(theta, operand) -> int:
    """Carriers the whole free walk makes."""
    _stride, total = flat_tile_strides(theta, operand)
    return max(1, -(-total // read_merge(theta, operand)))


def carrier_walk_slots(theta, operand) -> int:
    """Ring slots ONE pass over the free walk fills -- its carriers over a slot's capacity."""
    return max(1, -(-carrier_total(theta, operand) // carrier_capacity(theta, operand)))


def carrier_ring(theta, operand) -> bool:
    """Whether the ring counts CARRIERS rather than tiles.

    Only once the merge leaves more than one of them: a merge that spans the whole free walk
    makes it a single register, and then the ring is the reduction, exactly as for an unmerged
    operand whose unit is the whole walk.
    """
    return read_merge(theta, operand) > 1 and carrier_total(theta, operand) > 1


def carrier_reduction_span(theta, operand) -> int:
    """Unit indexes ONE carrier spans: the reduction digits its slot still carries."""
    digits, _grouping, group_extent = _rotation_block_digits(theta, operand)
    reduction = set(summation_names(theta))
    return _flatten_digits([d for d in digits if d[0] in reduction], {}, group_extent)[1]


def carrier_slot_occupancy(theta, operand, buffers) -> list:
    """Carriers each ring slot must hold.

    Non-uniform while the ring starts every trip on the same phase; where it CARRIES, a slot
    takes its neighbour's turn and every one of them must stand the ceiling.
    """
    width = carrier_capacity(theta, operand)
    total = carrier_total(theta, operand)
    walk = carrier_walk_slots(theta, operand)
    slots = max(1, int(buffers))
    # Each pass over the walk repeats the same occupancy, so the position WITHIN it decides.
    held = [max(0, min(width, total - (index % walk) * width)) for index in range(slots)]
    if any(value != width for value in held) and vgpr_ring_carries(
            theta, operand, operand.fragment.groups()[0], slots):
        return [width] * slots
    return [value or width for value in held]


def carrier_walk_step(theta, operand) -> int:
    """Walk positions ONE carrier advances.

    A merge spanning a whole axis takes that axis out of the walk, so a position is already a
    carrier; a merge that spans none leaves every tile in it and one carrier is `merge` of them.
    """
    merge = read_merge(theta, operand)
    if merge <= 1:
        return 1
    extents = transfer_extents(theta, operand)
    summation = {name for name, _extent in theta.geometry(operand).summation_modes}
    span = product(max(1, int(extents.get(name, 1)))
                   for name in varying_axes(theta, operand) if name not in summation)
    tiles = max(1, flat_tile_strides(theta, operand)[1])
    return max(1, merge // max(1, tiles // max(1, span)))


def rotation_unit_modes(theta, operand):
    """Modes whose tile product is one rotation unit before register grouping."""
    return list(theta.geometry(operand).rotation)


def grouping_modes(theta, operand):
    """The first non-region rotation mode: the one contiguous groups partition."""
    return list(theta.geometry(operand).grouping)


def grouping_mode_name(theta, operand):
    modes = grouping_modes(theta, operand)
    return modes[0][0] if modes and product(extent for _name, extent in modes) > 1 else None


def grouping_extent(theta, operand) -> int:
    return product(extent for _name, extent in grouping_modes(theta, operand))


def group_index_expr(theta, operand):
    groups = max(1, len(operand.fragment.groups()))
    modes = grouping_modes(theta, operand)
    if groups <= 1 or not modes:
        return Expr.constant(0)
    name, extent = modes[0]
    if extent % groups:
        raise RuntimeError(
            f"{operand.name}: grouping extent {extent} is not divisible by {groups} groups")
    # Contiguous ranges, repeated independently in every TDMSplit region.
    return (
        next(axis for axis in theta.ord if axis.name == name)
        // (extent // groups)
    ) % groups


def group_index(theta, operand, coord) -> int:
    return group_index_expr(theta, operand).evaluate(dict(coord))


def _flatten_digits(digits, at, group_wrap) -> tuple:
    """Mixed-radix value of `digits` under the coordinate `at`, and the extent they span."""
    value, total = 0, 1
    for name, extent, divisor, wrap in digits:
        raw = int(at.get(name, 0) or 0)
        if wrap:
            raw %= max(1, group_wrap if wrap is True else int(wrap))
        radix = max(1, -(-extent // divisor))
        value = value * radix + raw // divisor
        total *= radix
    return value, total


def _rotation_block_digits(theta, operand):
    """The digits one PU-sized ring slot distinguishes, with its grouping context."""
    groups = max(1, len(operand.fragment.groups()))
    grouping = grouping_mode_name(theta, operand)
    group_extent = max(1, grouping_extent(theta, operand) // groups)
    region_axes = getattr(operand, "factor_axes", ()) or ()
    movement = operand.trajectory.shared_read
    coverage = getattr(movement, "coverage", None) if movement is not None else None
    modes = register_unit_modes(theta, operand)
    if coverage is not None:
        ring = {name for name, _extent in ring_axes(
            theta, operand, operand.fragment.groups()[0])}
        modes = [(name, extent) for name, extent in theta.geometry(operand).varying
                 if name not in ring]
    kept = {name for name, _extent in register_unit_modes(theta, operand)}
    digits = [
        (name, group_extent if name == grouping else extent, 1, name == grouping)
        for name, extent in modes
        if name not in region_axes or name in kept
    ]
    # VG MOVED THE AXIS'S TOP FACTOR INTO THE SLOT, so the block keeps only what is left of it
    # and wraps there -- the same digit in two places would address past the allocation.
    split = vgpr_group_axis(theta, operand)
    if split is not None:
        name, radix = split
        digits = [(dname, max(1, dextent // radix) if dname == name else dextent, divisor,
                   max(1, dextent // radix) if dname == name else wrap)
                  for dname, dextent, divisor, wrap in digits]
    return digits, grouping, group_extent


def unit_tile_index(theta, operand, coord) -> int:
    """Dense lifetime-unit index inside this group's rotation block."""
    at = dict(coord)
    digits, _grouping, group_extent = _rotation_block_digits(theta, operand)
    movement = operand.trajectory.shared_read
    coverage = getattr(movement, "coverage", None) if movement is not None else None
    if coverage is None:
        return _flatten_digits(digits, at, group_extent)[0]

    reduction = set(summation_names(theta))
    reduction_value, reduction_total = _flatten_digits(
        [d for d in digits if d[0] in reduction], at, group_extent)
    # THE SLOT BOUNDARY IS A CARRIER, so the unit is the carrier's offset inside its own slot,
    # read off the FLAT index -- the only place a merge straddling the factor axis is stated.
    carrier = carrier_of_tile(theta, operand, flat_tile_index(theta, operand, at))
    return (carrier % carrier_capacity(theta, operand)) * reduction_total + reduction_value


def original_prefetch_unit_tiles(theta, operand) -> int:
    """Physical tiles in the global PLR unit, before region or register grouping."""
    return product(extent for _name, extent in original_prefetch_unit_modes(theta, operand))


def group_divides_unit(unit, group) -> bool:
    """True when ``group`` is at most 1 or it divides ``unit``.

    This is the one VgprGroup divisibility predicate. Each caller raises its own message.
    """
    return int(group) <= 1 or int(unit) % int(group) == 0


def prefetch_unit_tiles(theta, operand) -> int:
    """Physical tiles in one region's prefetch unit, before register grouping."""
    return product(extent for _name, extent in prefetch_unit_modes(theta, operand))


def register_unit_tiles(theta, operand) -> int:
    """Physical tiles in the unit the REGISTER FILE indexes -- what `register_layout` lays out."""
    return product(extent for _name, extent in register_unit_modes(theta, operand))


def group_prefetch_unit_tiles(theta, operand) -> int:
    """Physical tiles in one group's prefetch unit.

    Grouping changes the prefetch unit only when it partitions the prefetch axis itself.
    """
    unit = prefetch_unit_tiles(theta, operand)
    grouping = grouping_mode_name(theta, operand)
    if grouping and grouping in {name for name, _extent in prefetch_unit_modes(theta, operand)}:
        groups = max(1, len(operand.fragment.groups()))
        if unit % groups:
            raise RuntimeError(
                f"{operand.name}: prefetch unit {unit} is not divisible by {groups} groups")
        unit //= groups
    vg_axis = vgpr_group_axis(theta, operand)
    if vg_axis is not None:
        unit //= vg_axis[1]
    return max(1, unit)


def _covered_positions(theta, operand, modes, grouped=False) -> int:
    """Movement positions represented by physical ``modes`` after read coverage."""
    hop = operand.trajectory.shared_read
    coverage = getattr(hop, "coverage", None) if hop is not None else None
    grouping = grouping_mode_name(theta, operand) if grouped else None
    groups = max(1, len(operand.fragment.groups()))
    vg_axis = vgpr_group_axis(theta, operand) if grouped else None
    spans, total = {}, 1
    for name, extent in modes:
        if grouping == name:
            extent //= groups
        if vg_axis is not None and name == vg_axis[0]:
            extent //= vg_axis[1]
        spans[name] = max(1, extent)
        total *= max(1, extent)
    if coverage is None:
        return max(1, total)
    # The merge is an expression on the FLAT tile index, so count the carriers it makes over
    # this span; a per-axis factor only answers while a group lines up with one axis.
    stride, flat = {}, 1
    for name, extent in reversed(coverage_candidate_axes(theta, operand)):
        stride[name] = flat
        flat *= extent
    present = [(name, spans[name]) for name in stride if name in spans]
    if not present:
        return max(1, total)
    carriers = {coverage.carrier_of(sum(stride[name] * value
                                        for (name, _e), value in zip(present, combo)))
                for combo in _iproduct(*[range(extent) for _n, extent in present])}
    return max(1, len(carriers) * max(1, total // product(e for _n, e in present)))


#: Operands that ride a data tensor's walk: they own no storage region, they borrow one.
_COMPANIONS = ("MXSA", "MXSB", "Metadata")


def register_unit_modes(theta, operand, *, _base_unit=False):
    """The unit modes the REGISTER file indexes -- the region included when it must be.

    A region is normally stripped from the prefetch unit because it displaces an ADDRESS.  The
    register file is not region-displaced, so when the ring has more positions than buffers the
    region has nowhere left to live and two of its values land on one register.  Keep it in the
    unit index for exactly those operands; everyone else is unchanged.

    THE STORAGE REGIONS ONLY.  A slot is `PU / VG`, and a `WmmaFactor` axis is already inside PU
    -- it has no storage behind it, so it displaces no address and nothing was stripped from the
    unit to put back.  Widening on one lets `VgprAlloc`, read below as `ring_depths`, decide the
    slot SIZE: the same shape laid out 4 tiles per slot at VA=2 and 1 at VA=8.  A ring too short
    to separate its values is an under-allocation, not a wider buffer.
    """
    unit = prefetch_unit_modes(theta, operand)
    if _base_unit:
        return unit
    # A companion owns no storage axis of its own but RIDES its parent's, so its factor axis
    # still stands for one; only a data operand can answer this for itself.
    regions = set((getattr(operand, "factor_axes", ()) if str(operand.name) in _COMPANIONS
                   else getattr(operand, "region_axes", ())) or ())
    if not regions or not operand.fragment:
        return unit
    original = list(theta.geometry(operand).original_prefetch)
    if not any(name in regions for name, _extent in original):
        return unit
    # DEGENERATE UNIT: the split left nothing behind to index with.  A unit that still has an
    # extent of its own separates the region's values already.
    if product(extent for _name, extent in unit) > 1:
        return unit
    # AND THE RING MUST BE UNABLE TO SEPARATE THEM.  Asked of the ORIGINAL geometry: the guard
    # keeps the nested `ring_axes` on the un-widened unit, so this decides whether to widen
    # instead of reading back a ring that has already been widened.
    try:
        buffers = max(1, int(operand.fragment.ring_depths.get(
            operand.fragment.groups()[0], 1)))
    except Exception:
        return unit
    positions = ring_period(theta, operand, _base_unit=True)
    # AND THE RING MUST LAND ON THE SAME PHASE EVERY TRIP.  An uneven period rotates the ring
    # across the trip copies, which separates the collision on its own; an even one starts each
    # trip where the last began, so the two values share that register forever.
    if positions <= buffers or positions % buffers != 0:
        return unit
    return original


def group_prefetch_unit_positions(theta, operand, *, _base_unit=False) -> int:
    """Read-order positions in one grouped prefetch unit."""
    return _covered_positions(
        theta,
        operand,
        register_unit_modes(theta, operand, _base_unit=_base_unit),
        grouped=True,
    )


def rotation_unit_tiles(theta, operand) -> int:
    return product(extent for _name, extent in rotation_unit_modes(theta, operand))


def group_rotation_unit_tiles(theta, operand) -> int:
    """Tiles in one extra-axis value of one register group's rotation unit."""
    regions = set(getattr(operand, "factor_axes", ()) or ())
    modes = [(name, extent) for name, extent in rotation_unit_modes(theta, operand)
             if name not in regions]
    unit = product(extent for _name, extent in modes)
    grouping = grouping_mode_name(theta, operand)
    if grouping and grouping in {name for name, _extent in modes}:
        groups = max(1, len(operand.fragment.groups()))
        if unit % groups:
            raise RuntimeError(
                f"{operand.name}: rotation unit {unit} is not divisible by {groups} groups")
        unit //= groups
    return max(1, unit)


def reloads_whole_set(theta, operand) -> bool:
    """Whether this operand is invariant over the global outermost logical role."""
    return theta.geometry(operand).reloads_whole_set


def group_fan_reloads(theta, operand, group) -> int:
    """Distinct rotation units this group visits in one chunk."""
    if reloads_whole_set(theta, operand):
        return 1
    reduction_ring = _reduction_prefetch_ring_modes(theta, operand)
    if reduction_ring:
        return product(extent for _name, extent in reduction_ring)
    return product(extent for _name, extent in unit_enumerator_modes(theta, operand))


# ---  ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class MmaShape:
    """The compute grid decoded for one kiter."""
    m_tiles: int; n_tiles: int; k_tiles: int
    @property
    def count(self) -> int:
        return self.m_tiles * self.n_tiles * self.k_tiles


def group_physical_registers(theta, operand) -> int:
    """Physical registers one group's ring buffer occupies.

    A sub-agent SHARES the register rather than getting one of its own: the MX half-wave
    partner is block 2g+1 of the SAME VGPR, reached by the `matrix_*_scale:N` selector. It
    buys read-order positions, which `group_register_positions` counts and this does not.
    """
    positions = group_register_positions(theta, operand)
    agents = max(1, int(getattr(operand.fragment, "agent_group_size", 0) or 1))
    return max(1, positions // agents)


def group_register_positions(theta, operand, *, _base_unit=False) -> int:
    """Read-order register positions in one ``(group, ring slot)``: exactly one PU."""
    hop = operand.trajectory.shared_read
    if hop is not None and hop.coverage is not None:
        ring = {name for name, _extent in ring_axes(
            theta,
            operand,
            operand.fragment.groups()[0],
            _base_unit=_base_unit,
        )}
        modes = [(name, extent) for name, extent in theta.geometry(operand).varying
                 if name not in ring]
        grouping = grouping_mode_name(theta, operand)
        groups = max(1, len(operand.fragment.groups()))
        positions = product(
            max(1, extent // groups) if name == grouping else extent
            for name, extent in modes
        )
        active = len({
            (hop.coverage.carrier_of(tile), hop.coverage.slot_of(tile))
            for tile in range(max(1, positions))
        })
        agents = max(1, int(getattr(operand.fragment, "agent_group_size", 0) or 1))
        return max(1, active * agents)
    return group_prefetch_unit_positions(
        theta, operand, _base_unit=_base_unit)


def ring_slot_widths(theta, operand, group, depths) -> list:
    """Register positions each ring slot of `group` holds, outermost slot first."""
    depth = max(1, int(depths.get(operand.name, group)))
    positions = group_physical_registers(theta, operand)
    if not carrier_ring(theta, operand):
        # A SLOT NEVER HOLDS LESS THAN ONE FOLD.  Covering the parent's tiles can shorten the
        # ring -- that is the buffer COUNT, settled in `_set_register_depths` -- but it cannot
        # shave the last buffer: one read lands a whole fold, so a narrower slot is one the
        # instruction filling it would run straight out of.
        return [positions] * depth
    # The occupancy counts CARRIERS and a slot is measured in register positions.  One carrier
    # is `span` unit indexes -- the reduction digits the slot still carries, which `unit_index`
    # multiplies in -- and each of those steps the read's own width, as `leaves` addresses it.
    span = carrier_reduction_span(theta, operand)
    per = carrier_registers(theta, operand)
    return [max(1, held * span * per)
            for held in carrier_slot_occupancy(theta, operand, depth)]


def operand_footprint_regs(theta, operand, depths) -> int:
    """Logical VGPR footprint if register groups are packed independently."""
    if operand.is_output:
        return max(1, free_tiles(theta, operand) * frag_regs(theta, operand))
    total = sum(sum(ring_slot_widths(theta, operand, group, depths))
                for group in operand.fragment.groups())
    return max(1, total) * frag_regs(theta, operand)


def operand_emitted_regs(theta, operand, depths) -> int:
    """VGPRs reserved for GIR plus the scaffold-owned tail-loop read footprint."""
    return max(operand_footprint_regs(theta, operand, depths),
               max(1, free_tiles(theta, operand) * frag_regs(theta, operand)))


def vgpr_group(theta, operand) -> int:
    """VG -- the factor this operand's prefetch unit is DIVIDED by.

    Not a group count and not a region count: it divides the current prefetch unit after structural
    TDMSplit factors have already been removed from that unit.

    A COMPANION DOES NOT CARRY VG.  Its slot comes from the tile coverage of the parent tile it
    rides, which already spans at least as many tiles as the parent, so it never needs more
    rotation than the parent -- dividing it again would state a slot no read can fill.
    """
    if str(operand.name) in _COMPANIONS:
        return 1
    return max(1, int(getattr(operand.fragment, "vgpr_group", 1) or 1))


def vgpr_subdivided(theta, operand) -> bool:
    """Whether this operand's unit is smaller than its original unsplit prefetch unit.

    TDMSplit first changes the structural PU; VG independently divides that resulting PU.
    """
    return split_unit_divisor(theta, operand) > 1 or vgpr_group(theta, operand) > 1


def split_unit_divisor(theta, operand) -> int:
    """The factor TDMSplit removes from the unsplit PU, independent of VG."""
    return max(1, original_prefetch_unit_tiles(theta, operand)
               // max(1, prefetch_unit_tiles(theta, operand)))


def register_layout(theta, depths) -> dict:
    """Per-operand ``(group, slot) -> VGPR offset`` and total compact allocation."""
    layout = {}
    for operand in theta.operands:
        if operand.is_output or not operand.movements:
            continue
        offset, slots = 0, {}
        fragment_regs = frag_regs(theta, operand)
        for group_index, group in enumerate(operand.fragment.groups()):
            # A ring whose slots hold UNEQUAL carrier counts -- the merge granule did not
            # divide the unit -- pays for what each slot holds, not the widest one.
            for slot, width in enumerate(ring_slot_widths(theta, operand, group, depths)):
                slots[(group_index, slot)] = offset
                offset += width * fragment_regs
        layout[operand.name] = {"slots": slots, "total": offset}
        if carrier_ring(theta, operand):
            # THE SLOT'S OWN SHAPE.  A consumer that addresses off the whole tile walk counts the
            # digits the SLOT already names twice; it needs the carriers a slot holds and the
            # registers one carrier is to fold that walk back into the slot it lives in.
            layout[operand.name]["units"] = carrier_capacity(theta, operand)
            layout[operand.name]["unit_regs"] = carrier_registers(theta, operand)
    return layout


def _region_count(theta, operand) -> int:
    """Storage regions that are factors of this operand's rotation unit."""
    extents = {
        axis.name: int(axis.extent.constant_value)
        for axis in theta.inner_axes()
    }
    span = getattr(operand, "region_span", {}) or {}
    rotation = {name for name, _extent in rotation_unit_modes(theta, operand)}
    regions = [max(1, int(extents.get(axis, 1))) // max(1, int(span.get(axis, 1)))
               for axis in (getattr(operand, "region_axes", ()) or ())
               if axis in extents and axis in rotation]
    return product(regions) if regions else 1


# ===========================================================================

def operand_buffer_regs(theta, operand) -> int:
    """Registers this operand loads per kiter = the axes it varies over tiles x frag_regs."""
    return presence_tiles(theta, operand) * frag_regs(theta, operand)


def load_regs(theta, operand, hop) -> int:
    """Registers moved by ONE per-lane instruction = vector width packed into regs."""
    vw = hop.vector_elems or operand.frag_elems
    return max(1, ceil(vw * operand.elem_bytes / theta.reg_bytes))


def operand_tile_bytes(theta, operand) -> int:
    return presence_tiles(theta, operand) * operand.frag_elems * operand.elem_bytes * theta.lanes


def plan_transfers(theta, operand, hop) -> int:
    """Instructions this hop issues per kiter."""
    if hop.is_bulk:
        return max(1, hop.split)
    return max(1, ceil(operand_buffer_regs(theta, operand) / load_regs(theta, operand, hop)))


# ===========================================================================

def mma_shape(theta) -> MmaShape:
    """m_tiles x n_tiles x k_tiles for one kiter, derived from wmma_grid."""
    axis, n, k = wmma_grid(theta)
    return MmaShape(axis, n, k)


# --- integer layout arithmetic ------------------------------------------------------------

def tile_split(n: int, t: int) -> tuple:
    n = max(1, n)
    t = max(1, t)
    if n % t == 0:
        return (t, n // t)
    return (min(t, n), -(-n // t))


def n_tiles(n: int, t: int) -> int:
    """The tile count along an axis = `tile_split(n,t)[1]` = n//t (divisible)."""
    return max(1, tile_split(n, t)[1])


def product(extents) -> int:
    """Size of a `Layout(tuple(extents))` = product of the extents."""
    p = 1
    for e in extents:
        p *= max(1, int(e))
    return max(1, p)


def recast_count(elems: int, scale: int) -> int:
    elems = max(1, elems)
    scale = max(1, scale)
    return max(1, -(-elems // scale))


# --- what an operand varies over -------------------------------------------------------------

def summation_axes(theta):
    """The axes the output is not present on: the summation (K) axes."""
    on_output = set()
    for operand in theta.output_operands():
        on_output.update(axis.name for axis in presence_axes(theta, operand))
    served_by_waves = theta.wave_served_axes()
    return [axis for axis in theta.inner_axes()
            if axis.name not in on_output and axis.name not in served_by_waves]


def summation_names(theta):
    return set(theta._summation_names)


def free_axes(theta, operand):
    """The operand's own free (M or N) axes: the ones it varies over that are not summation."""
    summation = summation_names(theta)
    return [axis for axis in presence_axes(theta, operand) if axis.name not in summation]


def free_names(theta, operand):
    return [axis.name for axis in free_axes(theta, operand)]


def presence(theta, operand):
    return [axis.name for axis in presence_axes(theta, operand)]


def presence_axes(theta, operand, hop=None):
    """The axes this operand's data changes over on one transfer, or over all of them."""
    if hop is None:                                   # settled at construction; no coverage
        return list(theta.geometry(operand).presence)
    constant_over = transfer_broadcast(theta, operand, hop)
    coverage = transfer_coverage(theta, operand, hop)
    return [axis if axis.name not in coverage
            else Axis(
                axis.name,
                max(
                    1,
                    int(axis.extent.constant_value) // coverage[axis.name],
                ),
            )
            for axis in theta.inner_axes() if axis.name not in constant_over]


# --- the axes it varies over --------------------------------------------------------------

def prefetch_axis_name(theta, operand=None):
    axis = readahead_level(theta)
    return axis[0] if axis else None


def operand_level(theta, operand, operation):
    chunk = theta.summation_chunk_name()
    if operation is TENSOR_LOAD:
        inner = {axis.name for axis in theta.inner_axes()}
        region = next((r for r in getattr(operand, "region_axes", ()) if r in inner), None)
        return region if (region is not None and max(1, operand.split) > 1) else chunk
    varying = varying_axes(theta, operand)
    return varying[-1] if varying else chunk


def varying_axes(theta, operand):
    hop = operand.trajectory.fragment_fill
    constant_over = (broadcast_axes(theta, operand) if hop is None
                     else transfer_broadcast(theta, operand, hop))
    return [axis.name for axis in theta.inner_axes() if axis.name not in constant_over]


def reload_modes(theta, operand):
    """Operand read-order modes within one reduction chunk."""
    return list(varying_axes(theta, operand))


def _reduction_prefetch_ring_modes(theta, operand):
    """Reduction ring used when a free prefetch-unit factor is packed into each slot."""
    return list(theta.geometry(operand).reduction_ring)


def ring_axes(theta, operand, group, *, _base_unit=False):
    """Outer modes converted to this operand's dense PU-ring offset."""
    geometry = theta.geometry(operand)
    hop = operand.trajectory.shared_read
    if hop is not None and hop.coverage is not None and not (
            unit_free_modes(theta, operand) and carrier_total(theta, operand) == 1):
        # THE CARRIER SEPARATES THE WALK while there is more than one of it, so the ring is the
        # reduction alone.  With a single carrier there is no such index, and what the unit does
        # not keep is separated by the ring, exactly as for an unmerged operand.
        return list(geometry.summation_modes)
    # THE SAME UNIT THE REGISTER FILE INDEXES.  A region kept in the unit must not also be a
    # ring digit, or it moves the buffer AND the unit index and addresses itself twice.
    unit = {
        name
        for name, _extent in register_unit_modes(
            theta, operand, _base_unit=_base_unit)
    }
    return [(name, extent) for name, extent in geometry.varying if name not in unit]


def fold_use_span(theta, operand, group) -> int:
    """Ring positions ONE CARRIER must stay live across -- the floor a fold puts on the ring.

    THE LOAD ORDER AND THE USE ORDER COME APART once a read folds more than one tile: the fold
    takes tiles that are adjacent in LDS, the loop order consumes them one at a time, and it
    need not visit them together.  Every ring axis INNER to a folded axis turns between two of
    that carrier's members, so its slot may not be refilled until the ring has come back -- a
    shorter ring overwrites the fold's later members before they are read.

    1 when nothing is folded, which leaves every unmerged operand's ring exactly as it was.
    """
    hop = operand.trajectory.shared_read
    coverage = getattr(hop, "coverage", None) if hop is not None else None
    if coverage is None or read_merge(theta, operand) <= 1:
        return 1
    candidates = {name for name, _extent in coverage_candidate_axes(theta, operand)}
    folded = set(coverage_axes(theta, operand, coverage))
    folded |= {name for name, _extent in prefetch_unit_modes(theta, operand)
               if name in candidates}
    order = [axis.name for axis in theta.ord if axis.name != "iter"]
    outer = min((order.index(name) for name in folded if name in order), default=None)
    if outer is None:
        return 1
    return max(1, product(extent for name, extent in ring_axes(theta, operand, group)
                          if name in order and order.index(name) > outer))


def ring_slot(theta, operand, group, buffers, advance=0, strides=None):
    """Rotation slot of the coordinate reached by ``advance`` physical tile positions."""
    if buffers <= 1:
        return Expr.constant(0)
    extents = transfer_extents(theta, operand)
    varying = varying_axes(theta, operand)
    walk_strides = strides or axis_strides(theta, varying, extents)[0]
    if reloads_whole_set(theta, operand) and len(operand.fragment.groups()) == 1:
        shifted = _shifted_ring_slot(theta, operand, group, int(advance), walk_strides, buffers,
                                     read_coverage(theta, operand))
        return shifted if shifted is not None else Expr.constant(0)
    shifted = _shifted_ring_slot(theta, operand, group, int(advance), walk_strides, buffers,
                                 read_coverage(theta, operand))
    return shifted if shifted is not None else Expr.constant(0)


def axis_strides(theta, modes=None, extents=None):
    axes = list(theta.inner_axes())
    if modes is not None:
        axes = [axis for axis in axes if axis.name in modes]
    strides, place = {}, 1
    for axis in reversed(axes):  # innermost axis has stride 1
        strides[axis.name] = place
        place *= (extents or {}).get(
            axis.name,
            int(axis.extent.constant_value),
        )
    return strides, place       # place is now the product over `modes`


def transfer_extents(theta, operand) -> dict:
    """`{mode: extent}` as the operand's read hop sees them -- its the axes it varies over extents."""
    hop = operand.trajectory.fragment_fill
    extents = {
        axis.name: int(axis.extent.constant_value)
        for axis in theta.inner_axes()
    }
    if hop is not None:
        extents.update({
            axis.name: int(axis.extent.constant_value)
            for axis in presence_axes(theta, operand, hop)
        })
    return extents


def read_coverage(theta, operand) -> dict:
    """`{mode: q}` -- the partial coverage factor of the operand's read hop or `{}`."""
    hop = operand.trajectory.fragment_fill
    return {} if hop is None else transfer_coverage(theta, operand, hop)


def broadcast_width(theta, operand) -> int:
    varying = set(varying_axes(theta, operand))
    if not varying:
        return 1
    inner_names = [axis.name for axis in theta.inner_axes()]
    extents = {
        axis.name: int(axis.extent.constant_value)
        for axis in theta.inner_axes()
    }
    outermost_varying = min(inner_names.index(name) for name in varying)
    width = 1
    for name in inner_names[:outermost_varying]:
        if name not in varying and extents.get(name, 1) > 1:
            width *= extents[name]
    return width


def position_terms(strides, fold=None):
    return tuple((name, coef, max(1, int((fold or {}).get(name, 1))))
                 for name, coef in strides.items())


def _shifted_coord(theta, axis, shift, strides, _reload_span, extents, fold=None):
    name = axis.name
    if name not in strides:
        return axis
    terms = position_terms(strides, fold)
    coverage = max(1, int((fold or {}).get(name, 1)))
    stride = max(1, strides[name])
    extent = max(1, int(extents.get(name, 1)))
    position = _position(theta, terms, shift)
    if coverage > 1:
        return coverage * ((position // stride) % extent)
    return (position // stride) % extent


def ring_period(theta, operand, extra_axes=(), *, _base_unit=False) -> int:
    """PU-sized VA offsets traversed by one chunk.

    Every varying axis participates in the flattened position.  Region axes therefore advance
    the offset exactly like any other outer digit; neither VA nor the ring needs a region mode.
    """
    if carrier_ring(theta, operand):
        # A MERGED SLOT IS `generation * walk + carrier // capacity`, so one chunk traverses a
        # walk per generation.  Counting its TILES instead collapses a merge that spans the
        # whole free space to a single offset, and the ring reads as half its real length.
        return max(1, carrier_walk_slots(theta, operand) * product(
            max(1, extent) for _name, extent in theta.geometry(operand).summation_modes))
    ring_modes = ring_axes(
        theta,
        operand,
        operand.fragment.groups()[0],
        _base_unit=_base_unit,
    )
    ring_names = dict(ring_modes)
    extras = {getattr(axis, "name", axis) for axis in (extra_axes or ())}
    ring_modes = [
        (axis.name, ring_names.get(
            axis.name, int(axis.extent.constant_value)))
        for axis in theta.inner_axes()
        if axis.name in ring_names or axis.name in extras
    ]
    ring_positions = _covered_positions(theta, operand, ring_modes)
    ring_names = {name for name, _extent in ring_modes}
    unit_modes = [(name, extent) for name, extent in theta.geometry(operand).varying
                  if name not in ring_names]
    full_unit = _covered_positions(theta, operand, unit_modes)
    unit = group_register_positions(
        theta, operand, _base_unit=_base_unit)
    subdivisions = max(1, -(-full_unit // max(1, unit)))
    return max(1, ring_positions * subdivisions)


def vgpr_ring_carries(theta, operand, group, buffers, extra_axes=()) -> bool:
    """Whether one trip advances this VA ring to a different starting phase.

    A merged slot carries its trip digit like any other, so the test is the same one: a period
    the depth does not divide leaves each trip starting a phase further on.
    """
    return ring_period(theta, operand, extra_axes) % max(1, int(buffers)) != 0


def vgpr_group_axis(theta, operand):
    """The axis VG subdivides and by how much -- ``(name, radix)`` -- or ``None``.

    VG divides the unit, so a unit the enumerator counts once is now VG buffers; the factor that
    tells them apart is the TOP factor of the current innermost prefetch-unit axis. TDMSplit has
    already been removed from that unit and is not divided out again here.
    """
    radix = vgpr_group(theta, operand)
    modes = [(name, extent) for name, extent in prefetch_unit_modes(theta, operand)
             if max(1, extent) % radix == 0]
    return (modes[-1][0], radix) if radix > 1 and modes else None


def _shifted_ring_slot(theta, operand, group, shift, strides, buffers, fold=None):
    """The PU-sized ring slot the prefetched read writes, as an Expr."""
    extents = transfer_extents(theta, operand)
    position = _position(theta, position_terms(strides, fold), int(shift))

    walk_span = max(
        (
            max(1, int(stride)) * max(1, int(extents.get(name, 1)))
            for name, stride in strides.items()
        ),
        default=1,
    )
    merge = read_merge(theta, operand)
    if carrier_ring(theta, operand):
        # A MERGED READ FILLS ONE BUFFER, so the slot is the CARRIER's and not the tile's: the
        # boundary moves to whichever carrier the unit's last tile landed in.  Each digit is
        # taken by its OWN walk stride -- a reduction axis sitting between two free ones leaves
        # the free part no longer a contiguous span of the position.
        def digit(name):
            return (position // max(1, int(strides[name]))) % max(
                1, int(extents.get(name, 1)))

        tile_stride, _total = flat_tile_strides(theta, operand)
        flat = Expr.constant(0)
        for name, value in tile_stride.items():
            if name in strides:
                flat = flat + int(value) * digit(name)
        generation = Expr.constant(0)
        for name, _extent in theta.geometry(operand).summation_modes:
            if name in strides:
                generation = max(1, int(extents.get(name, 1))) * generation + digit(name)
        # THE TRIP IS A DIGIT OF THE SLOT, as it is for an unmerged ring below: every digit
        # above is taken modulo its own extent, so without this the phase a read-ahead carries
        # into the next trip is discarded and the ring restarts on buffer 0 every trip.
        return ((position // max(1, walk_span)) * ring_period(theta, operand)
                + generation * carrier_walk_slots(theta, operand)
                + flat // merge // carrier_capacity(theta, operand)) % max(1, buffers)

    base_ring = dict(ring_axes(theta, operand, group))
    varying = {name for name, _extent in theta.geometry(operand).varying}
    ring_modes = [
        (axis.name, base_ring.get(
            axis.name, int(axis.extent.constant_value)))
        for axis in theta.inner_axes()
        if axis.name in base_ring
        or (axis.name in strides and axis.name not in varying)
    ]
    ring_value = Expr.constant(0)
    for name, extent in ring_modes:
        if name not in strides:
            continue
        digit = (position // max(1, int(strides[name]))) % max(
            1, int(extents.get(name, extent)))
        ring_value = max(1, int(extent)) * ring_value + digit

    ring_names = {name for name, _extent in ring_modes}
    unit_modes = [(name, extent) for name, extent in theta.geometry(operand).varying
                  if name not in ring_names]
    unit_width = group_register_positions(theta, operand)
    full_unit = _covered_positions(theta, operand, unit_modes)
    subdivisions = max(1, -(-full_unit // max(1, unit_width)))
    unit_value = Expr.constant(0)
    for name, extent in unit_modes:
        if name not in strides:
            continue
        digit = (position // max(1, int(strides[name]))) % max(
            1, int(extents.get(name, extent)))
        unit_value = max(1, int(extent)) * unit_value + digit
    subunit = (unit_value // max(1, unit_width)) % subdivisions
    generation = position // max(1, walk_span)
    return (
        generation * ring_period(theta, operand)
        + subdivisions * ring_value
        + subunit
    ) % max(1, buffers)
