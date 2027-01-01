# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Which bound checks a window's accesses need, decided once, by the shared bound-check rule.

A global access is safe only when every element it touches lies inside its tensor:
``0 <= position < length`` on every tensor axis. Whether a side of that test can fail is a
build-time question with one answer, the tensor_transforms rule ``required_checks``: a side is
checked unless the ranges the IR proves for the window's positions show it cannot fail. No bound
is trusted -- an origin the IR says nothing about keeps both of its sides checked, and a tile
alignment is not a proof. The one statement taken unchecked is ``packed_runs_aligned=True`` for
packed data (below).

``explain_bounds_checks(b, ptr, window, tile_desc)`` answers that question for one access of
``load_fragment`` / ``store_fragment`` without emitting anything, as a :class:`BoundsCheckPlan`;
the verbs take the same decision from the same function, so the plan is what they emit. Print it
for one line per tensor axis and side.

How a window's positions are known. On each tensor axis ``a`` an element's position is
``origin[a] + coordinate``; the IR range walk splits the origin into a constant, per-wave parts and
a per-lane part (a wave offset), each with its proven range. A tile axis adds the tile's
coordinate, ``[0, extent)`` over the tile (the layout's per-lane term plus a register constant); a
leading axis (one the tile does not cover) is its origin alone. These ranges, against the bounds
``[0, length)`` of the tensor's own lengths, decide every side.

What each value of the plan means, in plain words:

- :class:`SideCheck` (one per side of each tensor axis):

  - ``NOT_NEEDED`` -- proven at build time that the side cannot fail; no code;
  - ``BY_BUFFER`` -- the buffer instruction's range check enforces it (upper sides only; not used
    until accesses go through buffer resources);
  - ``SCALAR_CHECK`` -- the side's position is the same for every lane (a leading axis, a tile
    axis of extent 1): one scalar compare per access;
  - ``PER_LANE_CHECK`` -- one compare per distinct lane value.

- :class:`VectorValidity` (how a vector of ``vector_width`` elements along ``vector_axis`` is
  decided): ``NOT_CHECKED`` (nothing is checked), ``FIRST_ELEMENT`` (every check has one answer
  for the whole vector) or ``FIRST_AND_LAST_ELEMENT`` (the vector may cross a bound: its first and
  last element decide it, and the valid elements form one span).

- :class:`AccessPath` -- the memory instructions: ``GLOBAL`` (global loads and stores) or
  ``BUFFER``. Every access is a global access today: a proven window reads and writes unmasked,
  a checked one masks every access by its validity (an element outside the tensor reads 0 and is
  not written, and no instruction touches it).

- :class:`GlobalForm` -- how a global access forms its addresses (the ``addresses`` line of
  ``print(plan)``): one 32-bit element index, a placed address, or a placed address under the
  access's validity.

Packed sub-byte data (fp4, fp6, i4) moves in whole 32-bit words and has no access of one element:
every access starts on a whole-word group and the tensor length along the stride-1 axis is a
whole number of groups, so the elements of a group share one validity. :func:`contiguous_run`
checks a compile-time origin and length, :func:`check_packed_runs_aligned` a runtime one by its
facts; only one the facts neither prove nor rule out rests on the caller's unchecked
``packed_runs_aligned=True``. A checked access of packed data moves one group, decided by its
first element.

One code for every tile: the decision is made per window, never per tile at run time, so a kernel
built for ragged shapes runs its checked code on interior tiles too (they pass every compare). The
fast path for shapes that are tile multiples is a second kernel, built with its lengths stated as
multiples of the tile and picked at launch with ``rocke.runtime.first_supported``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

from ...core.facts import stated_facts_of
from ...core.ir import GPU_CHECKED_VALUE_WRITER, Type, Value, fits_i32
from ...core.passes import constant_int
from ...core.storage import (
    elements_to_storage,
    is_register_packed,
    offset_to_storage,
    storage_group,
    storage_to_elements,
)
from ..mma_io import storage_element_type, storage_unit_bytes
from .analysis.vectorization import (
    MAX_ACCESS_BITS,
    widest_vector_units,
    widest_word_group,
)
from .descriptors import TensorWindow
from .encoding import lane_terms, register_coord_offsets
from .fragments import TileDesc
from .stated_relations import poly_of, proving_relation, relations_among
from .tensor_transforms.graph import TransformGraph, identity_graph
from .tensor_transforms.ranges import (
    AffineCoord,
    AxisBound,
    BoundCheck,
    CheckSide,
    Congruence,
    Interval,
    LoopStopWithoutMultipleOf,
    VectorRun,
    required_checks_within,
)
from .tensor_transforms.runs import end_residue, validity_uniform_over_run
from .tensor_transforms.walk import split_coordinate

if TYPE_CHECKING:
    from ...core.ir import IRBuilder
    from .descriptors import TensorDesc

__all__ = [
    "AccessPath",
    "AxisChecks",
    "BoundsCheckPlan",
    "DomainChecks",
    "GlobalForm",
    "SideCheck",
    "VectorValidity",
    "check_packed_runs_aligned",
    "check_tile_rank",
    "contiguous_run",
    "explain_bounds_checks",
    "is_lds",
    "leading_rank",
    "plan_window",
    "register_run",
]


class SideCheck(Enum):
    """How one side of one coordinate's bound is enforced."""

    NOT_NEEDED = "not needed (proven at build time)"
    BY_BUFFER = "checked by the buffer instruction"
    SCALAR_CHECK = "one scalar compare, the same for every lane"
    PER_LANE_CHECK = "one compare per lane"


class VectorValidity(Enum):
    """How the validity of one vector access is decided."""

    NOT_CHECKED = "not checked"
    FIRST_ELEMENT = "decided by its first element"
    FIRST_AND_LAST_ELEMENT = (
        "decided by its first and last element (it may cross a bound)"
    )


class AccessPath(Enum):
    """The memory instructions an access uses."""

    GLOBAL = "global memory instructions"
    BUFFER = "buffer memory instructions"


class GlobalForm(Enum):
    """How a global access forms its addresses; the verbs emit the form its plan names.

    - ``INDEX32``: every side proven, a plain window with int strides, no begin offset and every
      element offset inside i32 -- one i32 element index from the pointer.
    - ``PLACED``: every side proven otherwise -- the per-wave part of the address on the 64-bit
      pointer, the per-lane part as a zero-extended 32-bit byte offset.
    - ``MASKED``: a side is checked -- the placed address with every access under its validity, so
      no instruction touches an element outside the tensor.
    """

    INDEX32 = "one 32-bit element index from the pointer"
    PLACED = (
        "the per-wave part on the 64-bit pointer, the per-lane part a 32-bit offset"
    )
    MASKED = (
        "the per-wave part on the 64-bit pointer, the per-lane part a 32-bit offset, each "
        "access under its validity"
    )


@dataclass(frozen=True)
class AxisChecks:
    """How the two sides ``0 <= position`` and ``position < length`` of one axis are enforced."""

    lower: SideCheck
    upper: SideCheck


@dataclass(frozen=True)
class DomainChecks:
    """How the two sides of one graph coordinate's read domain are enforced, by the name the graph
    was built with."""

    coordinate: str
    lower: SideCheck
    upper: SideCheck


@dataclass(frozen=True)
class BoundsCheckPlan:
    """The checks one window access needs, and how they are enforced (built, never constructed by
    an author: :func:`explain_bounds_checks` returns it).

    - ``axes``: one :class:`AxisChecks` per TENSOR axis, leading axes included.
    - ``inputs`` / ``read_domains``: a transform-graph window's input extents and read domains;
      ``()`` for a plain :class:`~rocke.helpers.tiling.descriptors.TensorWindow`, whose input
      extents are its tensor bounds, reported once in ``axes``.
    - ``vector_axis``: the WINDOW axis each vector access runs along (``None`` for single-element
      accesses); ``vector_width``: the elements per access (every load is this wide);
      ``store_width``: the elements one store access of ``store_fragment`` writes -- on the
      ``INDEX32`` form one element, or one whole-word group of packed data, stored a word at a
      time, whose per-register stores the backend's store vectorizer may merge; else
      ``vector_width``; ``vector_validity``: how a vector's validity is decided.
    - ``edge_vectors_load_whole``: a vector crossing a bound is still one wide load, its elements
      outside replaced by a select (a buffer-path form; ``False`` on the global path).
    - ``path``: the memory instructions; ``form``: how a global access forms its addresses.
    - ``address_facts``: the relations between kernel parameters, as stated, that the build used to
      prove every element offset of the access fits one 32-bit index (``N le difference_of(...)``);
      empty when the numbers alone prove it or when the access does not take that form. A fact is
      named here only when the proof uses it.
    """

    axes: tuple[AxisChecks, ...]
    inputs: tuple[AxisChecks, ...]
    read_domains: tuple[DomainChecks, ...]
    vector_axis: int | None
    vector_width: int
    store_width: int
    vector_validity: VectorValidity
    edge_vectors_load_whole: bool
    path: AccessPath
    form: GlobalForm
    address_facts: tuple[str, ...] = ()
    # Internal (not part of the public API, but compared like the public fields): the upper
    # sides the buffer instruction checks (none on the global path), and per tensor axis the
    # loop stops whose missing multiple-of fact is the only reason its upper side is checked
    # (empty for every other axis; ``str`` prints the fix).
    _buffer_checked_sides: frozenset[CheckSide] = field(default=frozenset(), repr=False)
    _upper_side_loop_stops: tuple[tuple[LoopStopWithoutMultipleOf, ...], ...] = field(
        default=(), repr=False
    )

    def __str__(self) -> str:
        lines = [f"bounds checks ({self.path.value}):"]
        for axis, (checks, stops) in enumerate(
            zip(self.axes, self._upper_side_loop_stops, strict=True)
        ):
            lines.append(f"  tensor axis {axis}, lower side: {checks.lower.value}")
            lines.append(
                f"  tensor axis {axis}, upper side: {checks.upper.value}"
                + _multiple_of_fix_text(stops)
            )
        for i, checks in enumerate(self.inputs):
            lines.append(f"  graph input {i}, lower side: {checks.lower.value}")
            lines.append(f"  graph input {i}, upper side: {checks.upper.value}")
        for domain in self.read_domains:
            lines.append(
                f"  read domain of '{domain.coordinate}', lower side: {domain.lower.value}"
            )
            lines.append(
                f"  read domain of '{domain.coordinate}', upper side: {domain.upper.value}"
            )
        if self.vector_axis is None:
            lines.append(
                f"  each access is one element, validity {self.vector_validity.value}"
            )
        else:
            lines.append(
                f"  each access is {self.vector_width} elements along window axis "
                f"{self.vector_axis}, validity {self.vector_validity.value}"
            )
        lines.append(f"  addresses: {self.form.value}")
        if self.address_facts:
            lines.append(
                "  the 32-bit index is proven by the stated relations: "
                + "; ".join(self.address_facts)
            )
        return "\n".join(lines)


def _multiple_of_fix_text(stops: tuple[LoopStopWithoutMultipleOf, ...]) -> str:
    """The fix ``str(plan)`` appends to an upper side checked only because of ``stops`` (``""``
    when there are none): the one home of that text.

    For each loop length, the multiple to state is the least common multiple of the loop step and
    of the multiple the length already states, stated where its facts are stated: a kernel
    parameter's ``b.param`` declaration, or the ``b.gpu_checked_value`` call that returned it. A
    length whose facts the author does not state (a marker another helper wrote, or one with a
    non-zero residue) has no such fix, and then no part of the fix is printed.
    """
    fixes = [_state_multiple_of(stop.length, stop.step) for stop in stops]
    return "" if None in fixes else "".join(f" -- {fix}" for fix in fixes)


def _state_multiple_of(value: Value, divisor: int) -> str | None:
    """The fix that makes one runtime length or window origin, ``value``, provably a multiple of
    ``divisor`` (a loop step, or the elements of a packed dtype's whole-word group):
    ``state multiple_of=N ...`` where its facts are stated, N the least common multiple of
    ``divisor`` and the multiple ``value`` already states; or ``None`` when the author does not
    state that value's facts."""
    facts = stated_facts_of(value)
    if facts.residue != 0:
        return None
    multiple = math.lcm(divisor, facts.multiple_of)
    if value.param is not None:
        return (
            f"state multiple_of={multiple} on {value.param.name}'s b.param declaration"
        )
    if value.op is not None and value.op.attrs.get("by") == GPU_CHECKED_VALUE_WRITER:
        return (
            f"state multiple_of={multiple} in the b.gpu_checked_value call that returned "
            f"{value.name}"
        )
    return None


def explain_bounds_checks(
    b: IRBuilder,
    ptr: Value,
    window: TensorWindow,
    tile_desc: TileDesc,
    *,
    packed_runs_aligned: bool = False,
) -> BoundsCheckPlan:
    """The bound checks ``load_fragment`` / ``store_fragment`` apply to an access of ``tile_desc``
    through ``window`` and ``ptr`` -- which sides are proven, which are checked and how, how a
    vector's validity is decided and which memory instructions are used. Emits no IR.

    Give it the builder, pointer, window and tile the verb will be given, and the verb's
    ``packed_runs_aligned``: it reads the same origins through the same IR range walk (which may
    record the workgroup size a thread-id origin was walked with, exactly as the verb does), and
    refuses what the verb refuses (``packed_runs_aligned=True`` with a dtype that is not packed
    included), so it reports exactly what the verb emits::

        plan = explain_bounds_checks(b, a_ptr, a_win, a_desc)
        print(plan)          # one line per tensor axis and side

    ``ptr`` is a global pointer: LDS accesses are never bound-checked (the buffer holds the
    descriptor's whole span), so an LDS buffer is refused. A pointer parameter declared
    ``addr_space="constant"`` is refused when the access needs 64-bit pointer arithmetic (every
    form but the one-i32-index form), exactly as the verbs refuse it.
    """
    if is_lds(ptr):
        raise ValueError(
            "explain_bounds_checks: ptr is an LDS buffer -- LDS accesses are not bound-checked "
            "(the buffer holds the descriptor's whole span); explain an access through a global "
            "pointer"
        )
    plan, _ = plan_window(
        "explain_bounds_checks",
        b,
        ptr,
        window,
        tile_desc,
        packed_runs_aligned=packed_runs_aligned,
    )
    return plan


# --- the decision (shared with the verbs) -----------------------------------------------------------


def plan_window(
    verb: str,
    b: IRBuilder,
    ptr: Value,
    window: TensorWindow,
    tile_desc: TileDesc,
    *,
    packed_runs_aligned: bool = False,
) -> tuple[BoundsCheckPlan, tuple[AffineCoord, ...]]:
    """The plan of a global access through ``ptr``, and each tensor axis's origin as the IR range
    walk splits it (the verbs build their access coordinates from these splits). Refuses a
    pointer the plan's form cannot address (:func:`_require_pointer_for_form`), and packed data
    whose accesses would split a 32-bit word (:func:`contiguous_run`,
    :func:`check_packed_runs_aligned`, which reads ``packed_runs_aligned``, and
    :func:`_require_whole_word_lane_origin`)."""
    if not isinstance(window, TensorWindow):
        raise TypeError(
            f"{verb} takes a TensorWindow -- got a {type(window).__name__}; build one with "
            "make_window(tensor, origin)"
        )
    check_tile_rank(verb, window, tile_desc)
    tensor = window.tensor
    lead = leading_rank(window, len(tile_desc.shape))
    origins = tuple(split_coordinate(b, origin) for origin in window.origin)
    lanes = lane_terms(tile_desc.layout)

    tile_extents = (None,) * lead + tuple(tile_desc.shape)
    ranges = [
        _positions(origin, extent)
        for origin, extent in zip(origins, tile_extents, strict=True)
    ]
    per_lane = [
        origin.lane is not None or (axis >= lead and lanes[axis - lead].extent > 1)
        for axis, origin in enumerate(origins)
    ]

    graph = identity_graph(tensor.lengths)
    bounds = tuple(AxisBound.of(0, length) for length in tensor.lengths)
    checks = required_checks_within(graph, tuple(ranges), bounds)
    by_name = {check.coordinate: check for check in checks}
    axes = tuple(
        _axis_checks(by_name.get(name), per_lane[axis])
        for axis, name in enumerate(graph.outputs)
    )
    upper_side_loop_stops = _upper_side_loop_stops(
        graph, bounds, origins, tile_extents, by_name
    )

    dtype = tensor.dtype
    units = contiguous_run(tile_desc, window, dtype, verb=verb)
    check_packed_runs_aligned(
        verb, b, window, tile_desc, lds=False, packed_runs_aligned=packed_runs_aligned
    )
    checked = any(
        side is not SideCheck.NOT_NEEDED
        for axis in axes
        for side in (axis.lower, axis.upper)
    )
    packed = is_register_packed(dtype.name)
    if packed and checked:
        # Packed data has no access of one element, so a checked access moves one whole-word
        # group, whose elements share one validity (see the module docstring).
        units = storage_group(dtype.name)[1]
    width = storage_to_elements(dtype.name, units)
    vector_axis = None
    if width > 1:
        vector_axis = lead + tile_desc.layout.register_to_rh_major[-1] - 1
    if not checked:
        validity = VectorValidity.NOT_CHECKED
    elif (
        packed
        or width == 1
        or _uniform_over_every_vector(
            graph, checks, tile_desc, origins, lead, vector_axis, width
        )
    ):
        validity = VectorValidity.FIRST_ELEMENT
    else:
        validity = VectorValidity.FIRST_AND_LAST_ELEMENT

    address_facts: tuple[str, ...] = ()
    if checked:
        form = GlobalForm.MASKED
    elif (proof := _index32_proof(tensor, ranges)) is not None:
        form = GlobalForm.INDEX32
        address_facts = proof
    else:
        form = GlobalForm.PLACED
    # The one-index form stores element by element (a packed group word by word) for the backend's
    # store vectorizer to merge; every other form stores each access whole.
    store_width = storage_group(dtype.name)[0] if form is GlobalForm.INDEX32 else width
    plan = BoundsCheckPlan(
        axes=axes,
        inputs=(),
        read_domains=(),
        vector_axis=vector_axis,
        vector_width=width,
        store_width=store_width,
        vector_validity=validity,
        edge_vectors_load_whole=False,
        path=AccessPath.GLOBAL,
        address_facts=address_facts,
        form=form,
        _upper_side_loop_stops=upper_side_loop_stops,
    )
    _require_pointer_for_form(verb, ptr, form)
    if packed and form is not GlobalForm.INDEX32:
        _require_whole_word_lane_origin(verb, window, tile_desc, origins)
    return plan, origins


def _require_whole_word_lane_origin(
    verb: str,
    window: TensorWindow,
    tile_desc: TileDesc,
    origins: tuple[AffineCoord, ...],
) -> None:
    """Refuse packed data on the placed and masked forms when the window origin on the stride-1
    axis has a per-lane part the IR range walk does not prove is a whole number of word groups.

    Those forms turn the per-lane part of an address into a byte offset of its own, which is
    exact only on a whole group. Every other per-lane term is: the layout's lanes step by whole
    register runs along that axis, and every other stride is a whole number of groups
    (:func:`contiguous_run`)."""
    dtype = window.tensor.dtype
    group, _ = storage_group(dtype.name)
    run_axis, _ = register_run(tile_desc, window)
    origin = origins[run_axis]
    congruence = origin.lane_congruence
    if origin.lane is None or (
        congruence.modulus % group == 0 and congruence.residue % group == 0
    ):
        return
    raise NotImplementedError(
        f"{verb} of {dtype.name}: the window origin on the stride-1 axis has a per-lane part "
        f"({origin.lane.name}) the build cannot prove is a multiple of {group} elements (whole "
        "32-bit words) -- place the window at a per-wave origin on that axis -- "
        "TODO: not implemented yet"
    )


def _positions(origin: AffineCoord, tile_extent: int | None) -> Interval:
    """The positions one tensor axis takes: its origin's range, plus ``[0, tile_extent)`` on an
    axis the tile covers (``tile_extent`` is ``None`` on a leading axis: its origin alone).
    """
    if tile_extent is None:
        return origin.range
    return origin.range.plus(Interval(0, tile_extent))


def _upper_side_loop_stops(
    graph: TransformGraph,
    bounds: tuple[AxisBound, ...],
    origins: tuple[AffineCoord, ...],
    tile_extents: tuple[int | None, ...],
    checks_by_name: dict[str, BoundCheck],
) -> tuple[tuple[LoopStopWithoutMultipleOf, ...], ...]:
    """Per tensor axis, the loop stops whose missing multiple-of fact is the only reason its
    upper side is checked.

    They are the stops the IR range walk recorded on the axis origin's loop counters, kept when
    ``required_checks_within`` proves that upper side once each such counter has the range
    stating the fact would give it. Empty for an axis whose upper side is proven, has no such
    counter, or stays checked for another reason. The record reaches a counter that is a summand of
    the origin on its own (``k``, ``k + 16``, ``k`` plus a per-lane offset); a counter folded into a
    larger wave-uniform value (``k_base + k``) carries none.
    """
    ranges = [
        _positions(origin, extent)
        for origin, extent in zip(origins, tile_extents, strict=True)
    ]
    per_axis: list[tuple[LoopStopWithoutMultipleOf, ...]] = []
    for axis, name in enumerate(graph.outputs):
        check = checks_by_name.get(name)
        parts = origins[axis].uniform
        stops = tuple(
            part.loop_stop_without_multiple_of
            for part in parts
            if part.loop_stop_without_multiple_of is not None
        )
        if check is None or check.hi is None or not stops:
            per_axis.append(())
            continue
        stated_parts = tuple(
            (
                part
                if part.loop_stop_without_multiple_of is None
                else replace(
                    part, range=part.loop_stop_without_multiple_of.range_if_stated
                )
            )
            for part in parts
        )
        stated_ranges = list(ranges)
        stated_ranges[axis] = _positions(
            replace(origins[axis], uniform=stated_parts), tile_extents[axis]
        )
        still_checked = any(
            stated.coordinate == name and stated.hi is not None
            for stated in required_checks_within(graph, tuple(stated_ranges), bounds)
        )
        per_axis.append(() if still_checked else stops)
    return tuple(per_axis)


def _require_pointer_for_form(verb: str, ptr: Value, form: GlobalForm) -> None:
    """Refuse a constant-space pointer parameter for every form but ``INDEX32``.

    A pointer parameter declared ``addr_space="constant"`` lowers to ``ptr addrspace(4)``. The
    placed and masked forms move the per-wave part of the address onto the 64-bit pointer with
    core's ``global_ptr_*`` ops, which take only a global pointer and refuse this one at lowering,
    with no word about the window; so they refuse it here, at build, before any IR, naming the
    parameter -- a ``TypeError``, as core's refusal of a pointer in the wrong space is.

    The one-i32-index form stays exempt on purpose: it hands the pointer itself to core's global
    loads and stores, and relies on their lowering to handle a constant-space pointer -- to read
    through it in the constant address space and to refuse a store through it. The tiling layer
    adds no rule of its own there. Until core's lowering does both, such an access lowers to IR
    that names the pointer in the global address space, which LLVM rejects.
    """
    if form is GlobalForm.INDEX32:
        return
    param = ptr.param
    if param is not None and param.attrs.get("addr_space") == "constant":
        raise TypeError(
            f'{verb}: ptr is the parameter {param.name}, declared addr_space="constant"; a '
            "bound-checked or 64-bit-addressed access needs a global pointer -- declare "
            f"{param.name} without addr_space"
        )


def _axis_checks(check: BoundCheck | None, per_lane: bool) -> AxisChecks:
    """One tensor axis's two sides: ``NOT_NEEDED`` where the rule proved them, else the compare
    its position needs (a scalar one when the position is the same for every lane)."""
    kind = SideCheck.PER_LANE_CHECK if per_lane else SideCheck.SCALAR_CHECK
    if check is None:
        return AxisChecks(SideCheck.NOT_NEEDED, SideCheck.NOT_NEEDED)
    return AxisChecks(
        SideCheck.NOT_NEEDED if check.lo is None else kind,
        SideCheck.NOT_NEEDED if check.hi is None else kind,
    )


def _uniform_over_every_vector(
    graph: TransformGraph,
    checks: tuple[BoundCheck, ...],
    tile_desc: TileDesc,
    origins: tuple[AffineCoord, ...],
    lead: int,
    vector_axis: int,
    width: int,
) -> bool:
    """Every check has one answer for each whole vector, asked of the tensor_transforms run query
    for the first element of every vector.

    The first element is the origin plus the register offset of the vector's first register. The
    layout's per-lane term is left out: a vector runs along the innermost level of its axis, so
    every other level -- each lane bucket included -- moves the coordinate by a multiple of the
    run length, which the width divides; it cannot change the residue the query reads.
    """
    run = VectorRun(vector_axis, width)
    for register in range(0, tile_desc.register_count, width):
        offsets = register_coord_offsets(tile_desc.layout, register)
        coords = tuple(
            origin + AffineCoord.of_int(offsets[axis - lead] if axis >= lead else 0)
            for axis, origin in enumerate(origins)
        )
        if not validity_uniform_over_run(graph, checks, run, coords):
            return False
    return True


def _index32_proof(
    tensor: TensorDesc, ranges: list[Interval]
) -> tuple[str, ...] | None:
    """Whether the one-i32-element-index form can address every element of a proven window, and
    the stated relations the proof uses (``()`` when the numbers alone prove it); ``None`` when it
    is not proven. The form needs int strides and no begin offset.

    By the numbers: ``sum(position * stride)`` inside i32 over the positions' numeric ranges. By a
    stated relation, when the numbers do not do it: the window is proven, so every position lies
    in ``[0, length)``, and the largest offset is at most ``sum((length - 1) * stride)`` over the
    axes with a positive stride. With runtime lengths that is ``C + sum(...)`` for a relation that
    states a constant ``C`` at least ``sum(stride * length)`` over those lengths (``N le
    difference_of(2147483647, product_of(M, 4096))`` bounds ``4096 * M + N``); the offset fits when
    that stays inside i32.
    """
    if any(isinstance(stride, Value) for stride in tensor.strides):
        return None
    if any(not (isinstance(begin, int) and begin == 0) for begin in tensor.begin):
        return None
    least = most = 0
    numeric = True
    for positions, stride in zip(ranges, tensor.strides):
        lo, last = positions.numeric_ends()
        if lo is None or last is None:
            numeric = False
            break
        least += min(lo * stride, last * stride)
        most += max(lo * stride, last * stride)
    if numeric and fits_i32(least) and fits_i32(most):
        return ()
    return _index32_by_relation(tensor)


def _index32_by_relation(tensor: TensorDesc) -> tuple[str, ...] | None:
    """The stated relation that bounds a proven window's largest offset inside i32, as a
    one-text tuple, or ``None`` (see :func:`_index32_proof`)."""
    small: dict[tuple[str, ...], int] = {}
    extra = least = 0
    for length, stride in zip(tensor.lengths, tensor.strides):
        if isinstance(length, Value):
            term = poly_of(length)
            if stride < 0 or term is None:
                return None
            for key, coeff in term.items():
                small[key] = small.get(key, 0) + coeff * stride
            extra -= stride
        elif stride > 0:
            extra += (length - 1) * stride
        else:
            least += (length - 1) * stride
    small = {key: coeff for key, coeff in small.items() if coeff != 0}
    if not small or not fits_i32(least):
        return None
    relation = proving_relation(
        relations_among(tensor.lengths), small, big=None, values=tensor.lengths
    )
    if relation is None:
        return None
    bound = relation.big_poly().get((), 0)
    return (relation.text,) if fits_i32(bound + extra) else None


# --- the layout facts and the vector width -----------------------------------------------------------


def leading_rank(window: TensorWindow, tile_rank: int) -> int:
    """How many leading tensor axes a rank-``tile_rank`` tile leaves to the window origin. A tile
    covers the window's LAST axes, so tile axis ``i`` is tensor axis ``leading_rank + i``.
    """
    return window.tensor.rank - tile_rank


def check_tile_rank(verb: str, window: TensorWindow, tile_desc: TileDesc) -> None:
    """Fail fast unless the tile fits the window: a rank-t tile covers the window's last t axes."""
    tile_rank, window_rank = len(tile_desc.shape), window.tensor.rank
    if tile_rank > window_rank:
        raise ValueError(
            f"{verb}: the tile has rank {tile_rank} but the window has rank {window_rank} -- a "
            f"rank-t tile covers the window's last t axes, so t <= r"
        )


def is_lds(source: Any) -> bool:
    """True when `source` is an LDS buffer (an ``smem<...>`` value from ``smem_alloc``) rather
    than a global/constant ``ptr<...>``. Lets one verb serve both spaces -- the load/store op is
    chosen from the SOURCE, so the caller just hands the buffer (global ptr OR LDS smem) it has.
    """
    name = getattr(getattr(source, "type", None), "name", "")
    return isinstance(name, str) and name.startswith("smem")


# The one home of the storage elements whose runs the verbs access as one vector
# (``global_load_vN`` / ``smem_load_vN`` and their stores); every other storage element is accessed
# one unit at a time. tf32 is held and moved as i32.
_WIDE_OK = frozenset({"f16", "bf16", "f32", "i32", "fp8e4m3", "bf8e5m2", "i8"})


def register_run(tile_desc: TileDesc, window: TensorWindow) -> tuple[int, int] | None:
    """``(tensor axis, length)`` of the innermost register bucket when its registers are consecutive
    elements in memory, else ``None``.

    The innermost register bucket varies fastest in the register index. Its registers are
    consecutive positions on their axis only when the bucket is that axis's INNERMOST hierarchical
    level (levels of length 1 inside it do not count). A bucket on an outer level steps the position
    by the product of the levels inside it -- an interleaved layout holds positions 0, 4, 8, 12 in
    four consecutive registers -- so it gives no run. When the bucket is the innermost level of the
    tensor's stride-1 axis, its registers are memory-contiguous. Because both spaces address an
    element by ``sum(position * stride)``, that holds in LDS exactly as in global memory.
    """
    layout = tile_desc.layout
    majors, minors = layout.register_to_rh_major, layout.register_to_rh_minor
    if not majors:
        return None
    lead = leading_rank(window, len(tile_desc.shape))
    tile_axis = majors[-1] - 1  # innermost register bucket's X-dim -> tile axis
    run_axis = lead + tile_axis
    if tile_axis < 0 or window.tensor.strides[run_axis] != 1:
        return None
    inner_levels = layout.hierarchical_lengths[tile_axis][minors[-1] + 1 :]
    if math.prod(inner_levels) != 1:
        return None  # an outer level of its axis: consecutive registers are not consecutive positions
    return run_axis, layout.bucket_length(majors[-1], minors[-1])


def contiguous_run(
    tile_desc: TileDesc,
    window: TensorWindow,
    dtype: Type,
    *,
    lds: bool = False,
    verb: str = "load_fragment / store_fragment",
) -> int:
    """Storage units one access moves: the widest vector over the innermost stride-1 register run
    (:func:`register_run`) -> a single WIDE access; else 1 (one unit). `dtype` is the logical dtype;
    the width is counted in its storage units (:func:`~rocke.helpers.mma_io.storage_unit_bytes`),
    which are its elements for every dtype held one to one. Width is the largest power-of-two count
    of units, at most ``MAX_ACCESS_BITS`` wide, that divides the run
    (:func:`~rocke.helpers.tiling.analysis.vectorization.widest_vector_units`). The rule is the same
    in global memory and LDS (``lds``): both address an element by ``sum(position * stride)``.
    Whether a wide global access needs a bound check is a separate question, answered by the
    access's :class:`BoundsCheckPlan` (a checked vector is masked by its validity, never narrowed;
    packed data aside, below).

    The width must also divide every OTHER stride, leading axes included, so the positions on the
    other axes never start a run mid-vector (an odd batch stride would). A runtime stride divides
    by its stated multiple-of fact: ``lda`` stated ``multiple_of=8`` keeps an 8-wide f16 run, one
    stated without it keeps the access scalar. The alignment the access then claims is decided
    separately, from facts only (:func:`~rocke.helpers.tiling.safe_access.access_alignment`).

    A packed sub-byte dtype has no one-element access: its runs must be whole 32-bit words
    (:func:`_check_packed_runs`, which raises naming `verb` otherwise; a runtime origin or length
    is :func:`check_packed_runs_aligned`'s question), and an access moves the widest whole-group
    vector of words that divides the run (:func:`_packed_access_units`); :func:`plan_window`
    narrows a checked global one to one group.
    """
    if is_register_packed(dtype.name):
        return _packed_access_units(verb, tile_desc, window, dtype, lds)
    if storage_element_type(dtype).name not in _WIDE_OK:
        return 1
    run = register_run(tile_desc, window)
    if run is None:
        return 1
    run_axis, length = run
    other_strides = [
        _proven_stride(stride)
        for axis, stride in enumerate(window.tensor.strides)
        if axis != run_axis
    ]
    return widest_vector_units(
        length, storage_unit_bytes(dtype) * 8, other_strides=other_strides
    )


def _proven_stride(stride: int | Value) -> int:
    """``stride`` as the width rule tests it: an int stride itself; a runtime stride as the largest
    power of two, at most the one-byte units of the widest access (``MAX_ACCESS_BITS // 8``), that
    its stated multiple-of fact proves divides it. Every vector width is a power of two, so a width
    divides that stand-in exactly when the fact proves it divides the stride."""
    if not isinstance(stride, Value):
        return stride
    most_units = MAX_ACCESS_BITS // 8
    divisor = 1
    while divisor < most_units and end_residue(stride, 2 * divisor) == 0:
        divisor *= 2
    return divisor


def _check_packed_runs(
    verb: str,
    tile_desc: TileDesc,
    window: TensorWindow,
    dtype: Type,
    lds: bool,
) -> int:
    """Fail fast unless every access of a packed `dtype` moves whole 32-bit words, and return the
    run length in elements.

    A lane cannot write part of a word another lane owns, so each lane's registers must form runs of
    whole words along the tensor's stride-1 axis (:func:`register_run`; a multiple of the dtype's
    whole-word group, 8 elements for 4 bits, 16 for 6 bits), and each run must start on a group
    boundary: every other stride and the origin on the run axis are multiples of the group. A
    global access masks whole groups, so the tensor length along the stride-1 axis must be a
    multiple of the group too. LDS accesses are unclipped. A runtime stride and a slice's begin on
    the run axis are not implemented for packed data.

    A compile-time origin or length (:func:`rocke.core.passes.constant_int`: an int or an integer
    ``arith.constant``) is checked here; a runtime one is decided by
    :func:`check_packed_runs_aligned`."""
    group, _ = storage_group(dtype.name)
    run = register_run(tile_desc, window)
    length = 1 if run is None else run[1]
    # "an 8-element boundary", "a 16-element boundary"
    article = "an" if str(group).startswith("8") else "a"
    need = (
        f"{verb} of {dtype.name} needs each lane's registers to form runs of whole 32-bit words "
        f"along the tensor's stride-1 axis (multiples of {group} elements, starting on {article} "
        f"{group}-element boundary)"
    )
    if run is None or length % group:
        raise ValueError(
            f"{need}; this layout gives runs of {length} "
            f"{'element' if length == 1 else 'elements'} -- choose a layout whose innermost "
            "register run lies along the stride-1 axis"
        )
    run_axis = run[0]
    tensor = window.tensor
    for axis, stride in enumerate(tensor.strides):
        if isinstance(stride, Value):
            raise NotImplementedError(
                f"{verb} of {dtype.name}: tensor axis {axis} has a runtime stride -- packed "
                "sub-byte data takes int strides -- TODO: not implemented yet"
            )
        if axis != run_axis and stride % group:
            raise ValueError(
                f"{need}; tensor axis {axis} steps by {stride} elements, so its runs start off "
                f"that boundary -- pad that stride to a multiple of {group}"
            )
    if constant_int(tensor.begin[run_axis]) != 0:
        raise NotImplementedError(
            f"{verb} of {dtype.name}: the tensor is a slice whose begin on the stride-1 axis is "
            "not the constant 0 -- a slice of packed sub-byte data begins at 0 on that axis -- "
            "TODO: not implemented yet"
        )
    origin = constant_int(window.origin[run_axis])
    if origin is not None and origin % group:
        raise ValueError(
            f"{need}; the window origin on the stride-1 axis is {origin} -- place the window on a "
            f"multiple of {group}"
        )
    if not lds:
        tensor_length = constant_int(tensor.lengths[run_axis])
        if tensor_length is not None and tensor_length % group:
            raise ValueError(
                f"{verb} of {dtype.name} in global memory needs the tensor length along the "
                f"stride-1 axis to be a multiple of {group} elements (whole 32-bit words) -- got "
                f"{tensor_length}"
            )
    return length


def check_packed_runs_aligned(
    verb: str,
    b: IRBuilder,
    window: TensorWindow,
    tile_desc: TileDesc,
    *,
    lds: bool,
    packed_runs_aligned: bool,
) -> None:
    """Refuse a packed window whose runtime origin on the stride-1 axis, or in global memory whose
    runtime tensor length along it, is not a whole number of word groups; and refuse
    ``packed_runs_aligned=True`` for a dtype that is not packed, whose runtime origins and lengths
    need no statement. The layout's runs and a compile-time origin or length are
    :func:`contiguous_run`'s to check: a layout with no register run along the stride-1 axis is
    its refusal, and this check returns for one, so the two may be called in either order.

    An access of packed data moves whole 32-bit words, so a runtime origin off a group boundary
    would be rounded down to it, and a runtime length inside a group would leave the rest of that
    group unmasked, both without an error. A runtime value is decided by the facts the build has,
    as every bound is: an origin by the residue the IR range walk proves for it (``block_id * 32``
    is a multiple of 32), a length by its stated multiple-of fact (``multiple_of=8`` on its
    ``b.param``). Facts that prove a multiple of the group accept the value, and facts that rule
    one out refuse it, ``packed_runs_aligned=True`` or not. Facts that decide neither leave it to
    ``packed_runs_aligned=True``, the caller's word that it always is a multiple: the one statement
    about a bound the build takes unchecked, so a false one reads or writes the wrong words without
    an error.
    """
    dtype = window.tensor.dtype
    packed = is_register_packed(dtype.name)
    if packed_runs_aligned and not packed:
        raise ValueError(
            f"{verb} failed - packed_runs_aligned=True with {dtype.name}, expected a packed "
            f"sub-byte dtype (fp4, fp6, i4); {dtype.name} runtime origins and lengths need no "
            "statement, so drop the argument"
        )
    if not packed:
        return
    run = register_run(tile_desc, window)
    if run is None:
        return  # no run along the stride-1 axis: contiguous_run refuses the layout
    group, _ = storage_group(dtype.name)
    run_axis, _ = run
    origin = window.origin[run_axis]
    if constant_int(origin) is None:
        # The origin facts are the walk's, as every window position's are.
        _require_whole_word_groups(
            verb,
            dtype,
            "window origin",
            split_coordinate(b, origin).congruence,
            group,
            packed_runs_aligned,
            _state_multiple_of(origin, group)
            or f"build it as a multiple of {group}, such as block_id * {group}",
        )
    length = window.tensor.lengths[run_axis]
    if not lds and constant_int(length) is None:
        facts = stated_facts_of(length)
        _require_whole_word_groups(
            verb,
            dtype,
            "tensor length",
            Congruence(facts.multiple_of, facts.residue),
            group,
            packed_runs_aligned,
            _state_multiple_of(length, group),
        )


def _require_whole_word_groups(
    verb: str,
    dtype: Type,
    what: str,
    congruence: Congruence,
    group: int,
    packed_runs_aligned: bool,
    how_to_state: str | None,
) -> None:
    """Refuse the runtime ``what`` (``"window origin"`` or ``"tensor length"``) of packed `dtype`
    data unless ``congruence``, its facts, proves it a multiple of the `group` elements of one
    whole-word group, or decides nothing and ``packed_runs_aligned`` states it (see
    :func:`check_packed_runs_aligned`). ``how_to_state`` is the fix that states the fact where the
    value is made, or ``None`` when there is no such place."""
    on_groups = congruence.floor_mod(group)
    if on_groups.residue:
        raise ValueError(
            f"{verb} of {dtype.name} needs the {what} on the stride-1 axis to be a multiple of "
            f"{group} elements (whole 32-bit words), and its facts rule that out: it is "
            f"{on_groups.residue} more than a multiple of {on_groups.modulus}, so "
            "packed_runs_aligned=True cannot state it"
        )
    if on_groups.modulus == group or packed_runs_aligned:
        return
    statement = "pass packed_runs_aligned=True if it always is one (the build does not check that)"
    fix = statement if how_to_state is None else f"{how_to_state}, or {statement}"
    raise ValueError(
        f"{verb}: the {what} on the stride-1 axis is a runtime value the build cannot prove is a "
        f"multiple of {group} elements (whole 32-bit words of {dtype.name}) -- {fix}"
    )


def _packed_access_units(
    verb: str,
    tile_desc: TileDesc,
    window: TensorWindow,
    dtype: Type,
    lds: bool,
) -> int:
    """The words one access of a packed `dtype` moves (see :func:`contiguous_run`): the widest
    whole-group count, at most ``MAX_ACCESS_BITS`` wide, that divides the run and keeps every run
    start on a multiple of itself
    (:func:`~rocke.helpers.tiling.analysis.vectorization.widest_word_group`). In LDS a run starts
    at the window origin plus multiples of the strides, so a compile-time origin on the run axis
    must be a multiple of the access too; a runtime one is only known to be on a group boundary,
    so it gets one group per access. (A global access needs no alignment: the alignment it claims
    is decided from facts, :func:`~rocke.helpers.tiling.safe_access.access_alignment`.)
    """
    length = _check_packed_runs(verb, tile_desc, window, dtype, lds)
    _, group_words = storage_group(dtype.name)
    run_axis, _ = register_run(tile_desc, window)
    run_words = elements_to_storage(dtype.name, length)
    # Every other stride is a whole number of groups (_check_packed_runs), so it steps whole words.
    other_stride_words = [
        offset_to_storage(dtype.name, stride)
        for axis, stride in enumerate(window.tensor.strides)
        if axis != run_axis
    ]
    if lds:
        origin = constant_int(window.origin[run_axis])
        if origin is None:
            return group_words
        # The origin moves every run start, as a stride does.
        other_stride_words.append(offset_to_storage(dtype.name, origin))
    return widest_word_group(run_words, group_words, other_stride_words)
