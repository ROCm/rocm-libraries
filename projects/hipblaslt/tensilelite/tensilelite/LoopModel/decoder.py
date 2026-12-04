# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Theta frontend for the address-agnostic LoopIR."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
import heapq
import itertools

from . import traversal as geometry
from .loopir import (
    DS_LOAD,
    GLOBAL,
    IMMEDIATE,
    INPUT,
    OUTPUT,
    PROLOGUE,
    REGISTER,
    SHARED,
    SHORT,
    STEADY,
    TENSOR_LOAD,
    WAVE,
    Axis,
    Compare,
    CompletionClass,
    Compute,
    Cond,
    DRAIN,
    Effect,
    Expr,
    Let,
    Loop,
    Movement,
    Operand,
    Param,
    Program,
    Region,
    Switch,
    Transfer,
    WMMA,
    append,
    compose,
    expr_equivalent,
    find_loop,
    operations,
    pipeline,
    replace,
    rewrite_operation,
    substitute_operation,
    unroll,
    walk,
)
from .loopir.functional import (
    _append_region,
    _defer_loops,
    _drop_drain,
    _hoist_region,
    _repeat_steady,
    _rewrite_region,
    _schedule_runs,
    _unroll_region,
    _unroll_runs,
)
from .schedule import (
    Schedule,
    _read_placement,
    _readahead_shift,
    build_S,
    copy_first_operands,
    loads_in_place,
    preloaded_tiles,
)


READ_COMPLETION = CompletionClass("ds", WAVE)
LOAD_COMPLETION = CompletionClass("load", WAVE)


@dataclass(frozen=True)
class ThetaTargetProfile:
    """Target/lowering context deliberately kept outside LoopIR."""

    theta: object
    depths: object
    schedule: object
    read_prefetch: object
    read_advances: object
    read_issue_bindings: object
    read_signatures: object
    register_inplace: frozenset
    shared_inplace: frozenset
    copy_first: frozenset

    def shared_ring(self, operand: str) -> int:
        if self.theta.op(operand).trajectory.shared is None:
            return 0
        return max(1, int(self.depths.shared(operand, 1) or 1))

    def register_refill_in_place(self, operand: str) -> bool:
        """Whether the finalized read schedule reuses its physical register slot."""

        return operand in self.register_inplace

    def shared_refill_in_place(self, operand: str) -> bool:
        """Whether the finalized copy schedule overwrites its LDS generation."""

        return operand in self.shared_inplace

    def read_prefetch_steps(self, operation):
        return int(self.read_prefetch.get(operation._identity, 0))

    def read_advance(self, operation):
        return int(self.read_advances.get(operation._identity, 0))

    def read_issue(self, operation, environment):
        return tuple(
            (axis.name, int(value.evaluate(environment)))
            for axis, value in self.read_issue_bindings.get(
                operation._identity,
                (),
            )
        )

    def read_issue_axes(self, operation):
        return tuple(
            axis.name
            for axis, _value in self.read_issue_bindings.get(
                operation._identity,
                (),
            )
        )

    @staticmethod
    def _read_signature(operation):
        return tuple(
            (
                transfer.local_tile.operand.name,
                tuple(
                    expression.render()
                    for expression in transfer.local_tile.indices
                ),
                tuple(
                    expression.render()
                    for expression in operation.effect_for(index).tile.indices
                ),
                operation.effect_for(index).where.render(),
            )
            for index, transfer in enumerate(operation.transfers)
        )

    def validate(self, program):
        for operation in operations(program):
            if not isinstance(operation, Movement) \
                    or operation.op is not DS_LOAD:
                continue
            if self._read_signature(operation) not in self.read_signatures.get(
                operation._identity,
                (),
            ):
                raise RuntimeError(
                    "LoopIR read was changed after target facts were finalized; "
                    "re-finalize the decoded schedule before lowering"
                )

    def register_location(
        self,
        operand: str,
        coordinate,
        prefetch_steps=0,
        copy_phase=0,
        placement_environment=None,
        issue_axes=(),
    ):
        descriptor = self.theta.op(operand)
        if descriptor.fragment is None:
            return 0, 0, 1
        environment = dict(coordinate)
        labels = tuple(descriptor.fragment.groups()) or ("g0",)
        try:
            group = int(geometry.group_index(self.theta, descriptor, environment))
        except Exception:
            group = 0
        group = min(max(0, group), len(labels) - 1)
        label = labels[group]
        template_key = (
            operand,
            label,
            int(prefetch_steps),
            tuple(issue_axes),
        )
        template = self._register_placement_templates.get(template_key)
        if template is None:
            slots, _source = _read_placement(
                self.theta,
                descriptor,
                self.depths,
                prefetch_steps=int(prefetch_steps),
                groups=(label,),
                plans=self.schedule,
                split_axes=tuple(issue_axes),
            )
            expression = slots[0][1]
            width = (
                int(expression.args[1])
                if expression.op == "mod" else 1
            )
            carries = geometry.vgpr_ring_carries(
                self.theta,
                descriptor,
                label,
                width,
                issue_axes,
            )
            positions = (
                geometry.ring_positions(
                    self.theta,
                    descriptor,
                    label,
                    width,
                    issue_axes,
                )
                if carries else 0
            )
            template = expression, width, carries, positions
            self._register_placement_templates[template_key] = template
        expression, width, carries, positions = template
        bindings = dict(placement_environment or environment)
        axes = tuple(sorted(
            expression.free_axes(),
            key=lambda axis: (axis.name, id(axis)),
        ))
        axis_values = []
        for axis in axes:
            value = bindings.get(axis.name, bindings.get(axis, 0))
            bindings[axis] = value
            bindings[axis.name] = value
            axis_values.append(int(value))
        key = (
            group,
            template_key,
            tuple(axis_values),
            int(copy_phase or 0) if carries else 0,
        )
        cached = self._register_locations.get(key)
        if cached is not None:
            return cached
        try:
            slot = int(expression.evaluate(bindings))
        except Exception:
            slot = 0
        if carries:
            phase = int(copy_phase or 0)
            slot = (
                slot
                + phase * positions
            ) % width
        result = group, slot, width
        self._register_locations[key] = result
        return result

    @cached_property
    def _register_locations(self):
        return {}

    @cached_property
    def _register_placement_templates(self):
        return {}

    def unit_index(self, operand: str, coordinate) -> int:
        coordinate_key = tuple(sorted(
            (getattr(key, "name", key), value)
            for key, value in dict(coordinate).items()
        ))
        key = operand, coordinate_key
        if key in self._unit_indices:
            return self._unit_indices[key]
        try:
            result = int(geometry.unit_tile_index(
                self.theta,
                self.theta.op(operand),
                dict(coordinate),
            ))
        except Exception:
            result = 0
        self._unit_indices[key] = result
        return result

    @cached_property
    def _unit_indices(self):
        return {}

    def bulk_bytes(self, operand: str) -> int:
        return self._bulk_bytes[operand]

    def fragment_regs(self, operand: str) -> int:
        return self._fragment_regs[operand]

    @cached_property
    def _bulk_bytes(self):
        return {
            descriptor.name: (
                int(geometry.operand_tile_bytes(self.theta, descriptor))
                // max(1, int(descriptor.split))
            )
            for descriptor in self.theta.operands
        }

    @cached_property
    def _fragment_regs(self):
        return {
            descriptor.name: (
                int(geometry.frag_regs(self.theta, descriptor))
                if descriptor.fragment is not None else 0
            )
            for descriptor in self.theta.operands
        }

    def region_index(self, operand: str, coordinate) -> int:
        coordinate_key = tuple(sorted(dict(coordinate).items()))
        key = operand, coordinate_key
        if key in self._region_indices:
            return self._region_indices[key]
        values = tuple(self.theta.op(operand).region_of(coordinate))
        if not values:
            self._region_indices[key] = 0
            return 0
        result = 0
        extents = {
            axis.name: max(1, int(axis.extent.constant_value))
            for axis in self.theta.inner_axes()
        }
        descriptor = self.theta.op(operand)
        for axis_name, value in zip(descriptor.region_axes, values):
            span = max(1, int(descriptor.region_span.get(axis_name, 1)))
            radix = max(1, extents.get(axis_name, 1) // span)
            result = result * radix + int(value)
        self._region_indices[key] = result
        return result

    @cached_property
    def _region_indices(self):
        return {}

    @cached_property
    def metadata(self) -> dict:
        inner = tuple(self.theta.inner_axes())
        reads = [
            (operand, operand.trajectory.fragment_fill)
            for operand in self.theta.operands
            if operand.trajectory.fragment_fill is not None
        ]
        coverage_factors = {
            operand.name: geometry.coverage_factors(
                self.theta,
                operand,
                movement.coverage,
            )
            for operand, movement in reads
            if movement.coverage is not None
        }
        axis_extents = {
            axis.name: int(axis.extent.constant_value)
            for axis in self.theta.inner_axes()
        }
        coverage_axes = {
            name: tuple(
                (axis, int(factor))
                for axis, factor in factors.items()
                if axis_extents.get(axis) == int(factor)
            )
            for name, factors in coverage_factors.items()
        }
        read_fold = {
            name: {
                axis: int(factor)
                for axis, factor in factors.items()
                if axis_extents.get(axis) != int(factor)
            }
            for name, factors in coverage_factors.items()
        }
        read_fold = {
            name: factors for name, factors in read_fold.items() if factors
        }
        metadata = {
            "buffer_depths": self.depths,
            "vgpr_subdivided": any(
                operand.fragment is not None
                and geometry.vgpr_group_axis(self.theta, operand) is not None
                for operand in self.theta.operands
            ),
            "inner_axis_order": [axis.name for axis in inner],
            "axis_extents": {
                axis.name: int(axis.extent.constant_value)
                for axis in inner
            },
            "summation_axes": sorted(geometry.summation_names(self.theta)),
            "free_axes": {
                operand.name: geometry.free_names(self.theta, operand)
                for operand in self.theta.operands
            },
            "register_layout": geometry.register_layout(
                self.theta,
                self.depths,
            ),
            "region_axes": {
                operand.name: tuple(operand.region_axes)
                for operand in self.theta.operands
            },
            "operand_regions": {
                operand.name: max(1, operand.split)
                for operand in self.theta.operands
            },
            "region_span": {
                operand.name: dict(operand.region_span)
                for operand in self.theta.operands
            },
            "fused_copy_groups": [
                tuple(group) for group in self.theta.fused_copy_groups
            ],
            "unit_regions": {
                key: regions
                for key, _members, regions in self.theta.movement_units()
            },
            "unit_member_regions": {
                key: {
                    member.name: max(1, member.split)
                    for member in members
                }
                for key, members, _regions in self.theta.movement_units()
            },
            "agent_distributed": {
                operand.name: self.theta.agent_distributed(operand.name)
                for operand in self.theta.operands
            },
            "wave_relative_regions": {
                operand.name
                for operand in self.theta.operands
                if operand.trajectory.shared is not None
                and operand.trajectory.shared.regions.wave_relative
            },
            "read_coverage": {
                operand.name: movement.coverage
                for operand, movement in reads
                if movement.coverage is not None
            },
            "coverage_axes": coverage_axes,
            "read_fold": read_fold,
            "mma_inputs": [
                operand.name
                for operand in self.theta.operands
                if operand.is_input and operand.fragment is not None
            ][:2],
            "mma_scales": [
                operand.name
                for operand in self.theta.operands
                if operand.is_input and operand.fragment is not None
            ][2:],
            "per_region_completion": bool(self.theta.per_region_completion),
            # What a ring must ADVANCE by each trip, which the emitted slots alone cannot say:
            # `verify_dataflow.check_ring_rotation` compares the realized shift against it.
            # Keyed by the group's INDEX, which is what a plan action carries.
            "ring_rotation": {
                operand.name: {
                    index: (
                        geometry.group_ring_depth(self.theta, operand, group, self.depths),
                        geometry.ring_positions(
                            self.theta, operand, group,
                            geometry.group_ring_depth(
                                self.theta, operand, group, self.depths)),
                    )
                    for index, group in enumerate(operand.fragment.groups())
                }
                for operand in self.theta.operands
                if operand.fragment is not None and not operand.is_output
                and operand.movements
            },
        }
        return metadata

    def as_meta(self) -> dict:
        return self.metadata


@dataclass(frozen=True)
class DecodedSchedule:
    program: Program
    profile: ThetaTargetProfile





def _coverage_anchor(guard_axes, anchor, advance):
    """Where in its own coverage group a read fires: the leader, or the LAST member."""
    if not advance:
        return anchor
    return {**{name: step - 1 for name, step in guard_axes
               if step > 1 and name not in anchor},
            **anchor}


class _Decoder:
    def __init__(self, theta):
        self.theta = theta
        self.depths, _ = build_S(theta)
        self.schedule = Schedule(theta, self.depths)
        self._needs_refill_schedule = any(
            self.schedule.want(operand) > 0
            for operand in theta.operands
            if operand.trajectory.fragment_fill is not None
            and not operand.is_output
        )
        requested_steps = self.schedule.read_ahead_steps
        self._register_inplace = {
            (operand.name, group)
            for operand in theta.operands
            if operand.trajectory.fragment_fill is not None
            for group, depth in self.depths.groups_of(operand.name).items()
            if depth < 2 or loads_in_place(
                theta,
                operand,
                requested_steps,
                self.depths,
                groups=(group,),
                plans=self.schedule,
            )
        }
        chunk = theta.summation_chunk_name()
        self._shared_inplace = frozenset(
            operand.name
            for operand in theta.operands
            if operand.trajectory.shared is not None
            and (
                operand.trajectory.shared.ring_depth < 2
                or operand.trajectory.shared.ring_depth
                <= (
                    theta.off_at(operand, TENSOR_LOAD, chunk)
                    if chunk is not None else 0
                )
            )
        )
        self.copy_first = frozenset(
            copy_first_operands(theta, self.depths, self.schedule)
        )
        self.params = []
        self.axes = []
        self.axis_by_name = {}
        self._declare_axes()
        self.wave_axis = None
        self.agents = ()
        if int(getattr(theta, "wave_count", 1) or 1) > 1:
            self.wave_axis = Axis("wave", int(theta.wave_count))
            self.agents = ((self.wave_axis, WAVE),)
        self.operands = {}
        self._declare_operands()
        self.operation_offsets = {}
        self.operation_operand = {}
        self.operation_groups = {}
        self.copy_completions = {}
        self._operand_order = {
            operand.name: index for index, operand in enumerate(theta.operands)
        }
        levels = [
            axis.name for axis in theta.inner_axes()
            if axis.name not in theta.wave_served_axes()
        ]
        self._level_positions = {name: index for index, name in enumerate(levels)}
        copy_operands = [
            operand for operand in theta.operands
            if operand.trajectory.shared_fill is not None
        ]

        def copy_priority(operand):
            unit = next(
                (
                    members for _key, members, _regions in theta.movement_units()
                    if operand in members
                ),
                [operand],
            )
            return (
                min(self._read_site(member) for member in unit),
                sum(
                    geometry.operand_tile_bytes(theta, member)
                    // max(1, member.split)
                    for member in unit
                ),
                self._operand_order[operand.name],
            )

        self.copy_operands = tuple(sorted(copy_operands, key=copy_priority))
        self.copy_rank = {}
        for rank, operand in enumerate(self.copy_operands):
            key = next(
                (
                    key for key, members, _regions in theta.movement_units()
                    if operand in members
                ),
                (operand.name,),
            )
            for name in key:
                self.copy_rank.setdefault(name, rank)
        self.read_operands = tuple(
            operand for operand in theta.operands
            if operand.trajectory.fragment_fill is not None
            and not operand.is_output
        )
        self.read_level = {
            operand.name: geometry.operand_level(theta, operand, DS_LOAD)
            for operand in self.read_operands
        }
        self.inner_levels = tuple(
            descriptor for descriptor in theta.inner_axes()
            if descriptor.name not in theta.wave_served_axes()
        )
        self.read_operands = tuple(sorted(
            self.read_operands,
            key=self._read_issue_priority_descriptor,
        ))
        wmma_axes = (
            {
                axis
                for operand in theta.output_operands()
                for axis in geometry.presence(theta, operand)
            }
            | set(geometry.summation_names(theta))
        )
        self.leaf_axis = next(
            (
                descriptor.name
                for descriptor in reversed(self.inner_levels)
                if descriptor.name in wmma_axes
            ),
            self.inner_levels[-1].name if self.inner_levels else None,
        )
        self._read_cache = {}
        self._compute_cache = None
        self._register_occurrence_cache = {}

    def _declare_axes(self):
        runtime = 0
        for descriptor in self.theta.ord:
            static_extent = descriptor.extent.constant_value
            if static_extent is not None and int(static_extent) > 0:
                extent = int(static_extent)
            else:
                name = "T" if runtime == 0 else f"{descriptor.name}_extent"
                extent = Param(name)
                self.params.append(extent)
                runtime += 1
            axis = Axis(descriptor.name, extent)
            self.axes.append(axis)
            self.axis_by_name[descriptor.name] = axis

    def _operand_axis_names(self, descriptor):
        names = []
        if descriptor.is_input:
            names.extend(axis.name for axis in self.theta.outer_axes())
        names.extend(geometry.presence(self.theta, descriptor))
        return tuple(dict.fromkeys(name for name in names if name in self.axis_by_name))

    def _declare_operands(self):
        for descriptor in self.theta.operands:
            self.operands[descriptor.name] = Operand(
                descriptor.name,
                tuple(
                    self.axis_by_name[name]
                    for name in self._operand_axis_names(descriptor)
                ),
                OUTPUT if descriptor.is_output else INPUT,
            )

    def _tile(self, descriptor, offsets=None, replacements=None):
        offsets = dict(offsets or ())
        replacements = dict(replacements or ())
        operand = self.operands[descriptor.name]
        return operand[tuple(
            (axis + int(offsets.get(axis.name, 0) or 0)).substitute(replacements)
            for axis in operand.axes
        )]

    def _effect(
        self,
        descriptor,
        local_tile,
        *,
        semantic_tile=None,
        region=None,
    ):
        """Ask the frontend wiring for this explicit semantic effect."""

        tile = semantic_tile or local_tile
        if descriptor.effect is not None:
            return descriptor.effect(tile, self.wave_axis, region)
        return Effect(tile)

    def _read_tiles(self, descriptor):
        """The tiles ONE read of `descriptor` fills -- theta's merge, as the expression it is."""
        tile = self._tile(descriptor)
        movement = descriptor.trajectory.fragment_fill
        coverage = movement.coverage if movement is not None else None
        return tuple(
            tile.operand[indices]
            for indices in geometry.coverage_tile_group(
                self.theta, descriptor, coverage, tile
            )
        )

    def _movement(self, descriptor, movement):
        op = movement.op
        tiles = (
            (self._tile(descriptor),)
            if movement.op is TENSOR_LOAD
            else self._read_tiles(descriptor)
        )
        operation = Movement(
            op,
            tuple(
                Transfer(
                    tile,
                    movement.source.space,
                    movement.destination.space,
                    effect=self._effect(descriptor, tile),
                )
                for tile in tiles
            ),
            (
                self._copy_completion((descriptor.name,), 0)
                if movement.op is TENSOR_LOAD
                else READ_COMPLETION
                if movement.src is SHARED
                else LOAD_COMPLETION
            ),
        )
        self.operation_offsets[operation._identity] = dict(movement.offsets or {})
        self.operation_operand[operation._identity] = descriptor
        return operation

    def _copy_steps(self, key, members, region_count):
        """`(region, members moving together)` in issue order, one entry per tensor_load.

        ONE fuse group for this unit fuses the whole walk: every region carries every member that
        owns it, so a member with fewer regions drops off the end.  SEVERAL groups name the steps
        instead -- the first cooperative, each later one its own movement for the backend to
        bracket -- issued earlier-read operand first, and a member's region is how many earlier
        steps already moved it.
        """
        by_name = {member.name: member for member in members}
        groups = [g for g in self.theta.fused_copy_groups if set(g) <= set(key)]
        if len(groups) < 2:
            return [(region, [m for m in members if region < max(1, int(m.split))])
                    for region in range(max(1, int(region_count)))]
        steps, moved = [], {}
        for group in groups[:1] + sorted(groups[1:], key=lambda g: min(
                (self._read_site(by_name[n]), self._operand_order[n])
                for n in g if n in by_name)):
            moving = [by_name[n] for n in group
                      if n in by_name and moved.get(n, 0) < max(1, int(by_name[n].split))]
            if not moving:
                continue
            region = max(moved.get(member.name, 0) for member in moving)
            steps.append((region, moving))
            for member in moving:
                moved[member.name] = region + 1
        return steps

    def _read_site(self, descriptor):
        """Where this operand's LDS read sits in the nest; -1 is outside every level.

        Smaller is earlier: an operand read at an outer level is reached before one read inside it.
        """
        return self._level_positions.get(
            geometry.operand_level(self.theta, descriptor, DS_LOAD), -1)

    def _copy_completion(self, unit, region):
        key = (
            tuple(unit),
            int(region) if self.theta.per_region_completion else None,
        )
        return self.copy_completions.setdefault(
            key,
            CompletionClass("tensor", WAVE),
        )

    def _nested(self, node, axis_names):
        body = (node,)
        for descriptor in reversed(self.theta.inner_axes()):
            if descriptor.name not in axis_names:
                continue
            axis = self.axis_by_name[descriptor.name]
            body = (Loop(axis, 0, axis.extent, body),)
        return body

    def _movement_axes(self, descriptor, movement):
        if movement.op is TENSOR_LOAD:
            return set(descriptor.region_axes)
        try:
            return {
                axis.name
                for axis in geometry.presence_axes(
                    self.theta,
                    descriptor,
                    hop=movement,
                )
            }
        except Exception:
            return set(self._operand_axis_names(descriptor))

    def _copy_nodes(self):
        by_name = {operand.name: operand for operand in self.theta.operands}
        output = []
        handled = set()
        units = list(self.theta.movement_units())
        units.sort(key=lambda unit: min(
            self.copy_rank.get(member.name, len(self.copy_rank))
            for member in unit[1]
        ))

        def region_values(member, region):
            result = {}
            value = int(region)
            for name in reversed(tuple(member.region_axes)):
                axis = self.axis_by_name[name]
                span = max(1, int(member.region_span.get(name, 1)))
                radix = max(
                    1,
                    int(axis.extent.constant_value) // span,
                )
                result[axis] = (value % radix) * span
                value //= radix
            return result

        for _key, members, region_count in units:
            members = [
                member for member in members
                if member.name in by_name
                and member.trajectory.shared_fill is not None
            ]
            if not members:
                continue
            driver = max(members, key=lambda member: max(1, member.split))
            active = set(driver.region_axes)
            for region, moving in self._copy_steps(_key, members, region_count):
                transfers = []
                for member in moving:
                    movement = member.trajectory.shared_fill
                    local_tile = self._tile(
                        member,
                        replacements=region_values(member, region),
                    )
                    semantic_tile = self._tile(member)
                    covered_axes = tuple(
                        axis for axis in local_tile.operand.axes
                        if axis.name in active
                        and axis.name not in member.region_axes
                        and axis.extent.constant_value is not None
                        and int(axis.extent.constant_value) > 1
                    )
                    covered_values = tuple(
                        range(int(axis.extent.constant_value))
                        for axis in covered_axes
                    )
                    for values in (
                        itertools.product(*covered_values)
                        if covered_values else ((),)
                    ):
                        covered_by_id = {
                            id(axis): value
                            for axis, value in zip(covered_axes, values)
                        }
                        member_tile = (
                            local_tile.operand[tuple(
                                (
                                    Expr.constant(covered_by_id[id(operand_axis)])
                                    if id(operand_axis) in covered_by_id
                                    else expression
                                )
                                for operand_axis, expression in zip(
                                    local_tile.operand.axes,
                                    local_tile.indices,
                                )
                            )]
                            if covered_axes else local_tile
                        )
                        semantic_member = (
                            semantic_tile.operand[tuple(
                                (
                                    Expr.constant(covered_by_id[id(operand_axis)])
                                    if id(operand_axis) in covered_by_id
                                    else expression
                                )
                                for operand_axis, expression in zip(
                                    semantic_tile.operand.axes,
                                    semantic_tile.indices,
                                )
                            )]
                            if covered_axes else semantic_tile
                        )
                        transfers.append(Transfer(
                            member_tile,
                            movement.source.space,
                            movement.destination.space,
                            effect=self._effect(
                                member,
                                member_tile,
                                semantic_tile=semantic_member,
                                region=region,
                            ),
                        ))
                    handled.add(member.name)
                if transfers:
                    operation = Movement(
                        TENSOR_LOAD,
                        tuple(transfers),
                        self._copy_completion(
                            tuple(member.name for member in members),
                            region,
                        ),
                    )
                    offsets = {}
                    for member in members:
                        offsets.update(dict(
                            member.trajectory.shared_fill.offsets or {}
                        ))
                    self.operation_offsets[operation._identity] = offsets
                    output.append(operation)
        for descriptor in self.copy_operands:
            movement = descriptor.trajectory.shared_fill
            if movement is None or descriptor.name in handled:
                continue
            operation = self._movement(descriptor, movement)
            output.extend(self._nested(
                operation,
                self._movement_axes(descriptor, movement),
            ))
        return tuple(output)

    def _reads_for_operand(self, descriptor):
        cached = self._read_cache.get(descriptor.name)
        if cached is not None:
            return cached
        movement = descriptor.trajectory.fragment_fill
        groups = tuple(descriptor.fragment.groups()) or ("g0",)
        values = []
        for group in groups:
            operation = self._movement(descriptor, movement)
            self.operation_groups[operation._identity] = (group,)
            values.append(operation)
        values = tuple(values)
        self._read_cache[descriptor.name] = values
        return values

    def _compute_node(self):
        if self._compute_cache is not None:
            return self._compute_cache
        reads = []
        writes = []
        read_names = {descriptor.name for descriptor in self.read_operands}
        for descriptor in self.theta.operands:
            if descriptor.name not in read_names:
                continue
            access = self._tile(descriptor)
            reads.extend(
                access for _group in (
                    tuple(descriptor.fragment.groups()) or ("g0",)
                )
            )
        for descriptor in self.theta.output_operands():
            if descriptor.fragment is not None:
                writes.append(self._tile(descriptor))
        self._compute_cache = Compute(
            WMMA,
            tuple(reads),
            tuple(writes),
            IMMEDIATE,
        )
        return self._compute_cache

    def _refill_split_axes(self, descriptor):
        """Issue-axis duplication is not a refill schedule."""
        return ()

    def _read_issue_priority_descriptor(self, descriptor):
        groups = tuple(descriptor.fragment.groups()) or ("g0",)
        wanted = self.schedule.want(descriptor)
        depth = min(
            self.schedule.steps(descriptor, group, wanted)
            for group in groups
        )
        advance, strides, span, extents = _readahead_shift(
            self.theta,
            descriptor,
            depth,
            self.depths,
            plans=self.schedule,
            split_axes=self._refill_split_axes(descriptor),
        )
        coverage = geometry.read_coverage(self.theta, descriptor)
        varying = set(geometry.varying_axes(self.theta, descriptor))
        environment = {
            axis.name: 0 for axis in self.theta.inner_axes()
        }
        coordinate = tuple(
            int(geometry._shifted_coord(
                self.theta,
                axis,
                advance,
                strides,
                span,
                extents,
                coverage,
            ).evaluate(environment))
            if axis.name in varying else 0
            for axis in self.theta.inner_axes()
        )
        width = min(
            max(1, int(self.depths.get(descriptor.name, group)))
            for group in groups
        )
        return (
            coordinate,
            self.copy_rank.get(descriptor.name, len(self.copy_rank)),
            geometry.frag_regs(self.theta, descriptor),
            depth,
            width,
            self._operand_order[descriptor.name],
        )

    def _read_guard_axes(self, descriptor, depth):
        varying = set(geometry.varying_axes(self.theta, descriptor))
        split = set(self._refill_split_axes(descriptor))
        values = [
            (axis.name, 0)
            for axis in self.inner_levels[:depth]
            if axis.name not in varying and axis.name not in split
        ]
        coverage = geometry.read_coverage(self.theta, descriptor)
        values.extend(
            (axis.name, int(coverage[axis.name]))
            for axis in self.inner_levels
            if axis.name in coverage
        )
        return tuple(dict(values).items())

    def _read_coverage_guard(self, descriptor):
        """The leader condition the per-axis factors could not state, or None."""
        movement = descriptor.trajectory.fragment_fill
        coverage = movement.coverage if movement is not None else None
        named = 1
        for factor in geometry.coverage_factors(self.theta, descriptor, coverage).values():
            named *= int(factor)
        return geometry.coverage_leader_expr(
            self.theta, descriptor, coverage, self.axis_by_name, named
        )

    def _guard_read(self, node, guard_axes, values, leader=None):
        body = (node,)
        if leader is not None:
            body = (Cond(leader == 0, body, ()),)
        for name, step in reversed(guard_axes):
            axis = self.axis_by_name[name]
            expression = axis % step if step > 1 else axis
            body = (Cond(expression == int(values.get(name, 0)), body, ()),)
        return body[0]

    def _reload_cycle(self, descriptor, groups):
        selected = tuple(groups or descriptor.fragment.groups())
        width = min(
            geometry.group_ring_depth(
                self.theta, descriptor, group, self.depths
            )
            for group in selected
        )
        # The cycle is compared against `advance`, which `_readahead_shift` states in the frame
        # the ring rotates in: CARRIERS once reads are merged, tile positions otherwise.
        unit = (geometry.carrier_capacity(self.theta, descriptor)
                if geometry.carrier_ring(self.theta, descriptor)
                else geometry.group_register_positions(self.theta, descriptor))
        return max(1, width * unit)

    def _read_anchor(self, descriptor, groups, depth, invariant):
        if not invariant:
            return {}
        wanted = {}
        for group in (groups or descriptor.fragment.groups()):
            positions = geometry.reload_anchor(
                self.theta,
                descriptor,
                group,
                max(1, self.depths.get(descriptor.name, group)),
                depth,
            )
            if positions is None:
                return {}
            for coordinate in positions.values():
                for name, value in coordinate.items():
                    if name in invariant and value:
                        wanted.setdefault(name, value)
        return wanted

    def _place_read(self, operation, depth):
        descriptor = self.operation_operand[operation._identity]
        groups = self.operation_groups.get(operation._identity)
        advance, span, position, _replacements = self._read_retiming(operation)
        guard_axes = self._read_guard_axes(descriptor, depth)
        leader = self._read_coverage_guard(descriptor)
        invariant = {name for name, step in guard_axes if step == 0}
        reload_cycle = self._reload_cycle(descriptor, groups)
        remainder = advance % reload_cycle if advance else 0
        # Only the INNERMOST broadcast axis may defer: deferring across an outer one moves the
        # read past the consumers of every inner iteration, so the refill lands after the use it
        # feeds whenever the read runs less than a full ring ahead.
        innermost = next((name for name, _step in reversed(guard_axes) if name in invariant), None)
        late_values = {
            name: (max(0, int(self.axis_by_name[name].extent.constant_value) - 1)
                   if name == innermost else 0)
            for name in invariant
        }
        if remainder and invariant:
            selected = tuple(groups or descriptor.fragment.groups())
            carries = any(
                geometry.vgpr_ring_carries(
                    self.theta,
                    descriptor,
                    group,
                    geometry.group_ring_depth(
                        self.theta, descriptor, group, self.depths
                    ),
                )
                for group in selected
            )
            guard_cycle = (
                max(reload_cycle, span)
                if carries and not self._refill_split_axes(descriptor)
                else reload_cycle
            )
            nowrap = position % guard_cycle < reload_cycle - remainder
            return (
                Cond(
                    nowrap,
                    (Cond(
                        position + advance < span,
                        # The SHORT arm collapses this to its THEN body, which is the warm-up
                        # it needs: no earlier generation exists there, so the group's leader
                        # must write before the first member is read.
                        (self._guard_read(operation, guard_axes, {}, leader),),
                        (self._guard_read(
                            operation, guard_axes,
                            _coverage_anchor(guard_axes, {}, advance), leader),),
                    ),),
                    (self._guard_read(operation, guard_axes, late_values, leader),),
                ),
                True,
            )
        if advance >= reload_cycle and not remainder and invariant:
            anchor = late_values
        else:
            anchor = self._read_anchor(
                descriptor, groups, advance, invariant
            )
        late = _coverage_anchor(guard_axes, anchor, advance)
        if late == anchor:
            return (
                self._guard_read(operation, guard_axes, anchor, leader),
                bool(advance),
            )
        return (
            Cond(
                position + advance < span,
                (self._guard_read(operation, guard_axes, anchor, leader),),
                (self._guard_read(operation, guard_axes, late, leader),),
            ),
            bool(advance),
        )

    def _suppressed_read(self, operation):
        descriptor = self.operation_operand[operation._identity]
        groups = self.operation_groups.get(operation._identity)
        advance, span, position, _replacements = self._read_retiming(operation)
        depth = next(
            (
                index for index, axis in enumerate(self.inner_levels)
                if axis.name == self.read_level[descriptor.name]
            ),
            None,
        )
        if depth is None:
            return operation
        guard_axes = self._read_guard_axes(descriptor, depth)
        leader = self._read_coverage_guard(descriptor)
        invariant = {name for name, step in guard_axes if step == 0}
        anchor = self._read_anchor(
            descriptor,
            groups,
            advance,
            invariant,
        )
        node = self._guard_read(operation, guard_axes, anchor, leader)
        return Cond(
            position + advance < span,
            (node,),
            (),
        )

    def _inner_nest(self):
        if not self.inner_levels:
            return (self._compute_node(),)

        by_level = {descriptor.name: [] for descriptor in self.inner_levels}
        head = []
        for descriptor in self.read_operands:
            target = by_level.get(self.read_level[descriptor.name], head)
            target.extend(self._reads_for_operand(descriptor))

        def build(depth):
            descriptor = self.inner_levels[depth]
            candidates = by_level[descriptor.name]
            leading = []
            trailing = []
            for operation in candidates:
                node, runs_ahead = self._place_read(operation, depth)
                (trailing if runs_ahead else leading).append(node)
            body = list(leading)
            if descriptor.name == self.leaf_axis:
                body.append(self._compute_node())
            if depth + 1 < len(self.inner_levels):
                body.append(build(depth + 1))
            body.extend(trailing)
            axis = self.axis_by_name[descriptor.name]
            return Loop(axis, 0, axis.extent, tuple(body))

        return tuple(head) + (build(0),)

    def _store_nodes(self):
        output = []
        for descriptor in self.theta.operands:
            if not descriptor.is_output:
                continue
            for movement in descriptor.movements:
                operation = self._movement(descriptor, movement)
                output.extend(self._nested(
                    operation,
                    set(self._operand_axis_names(descriptor)),
                ))
        return tuple(output)

    def _iteration_tree(self):
        body = self._copy_nodes() + self._inner_nest() + self._store_nodes()
        for descriptor in reversed(self.theta.outer_axes()):
            axis = self.axis_by_name[descriptor.name]
            body = (Loop(axis, 0, axis.extent, body),)
        return body

    def _apply_pipelines(self, program):
        current = program
        for descriptor in reversed(self.theta.ord):
            if descriptor.extent.constant_value != 0:
                continue
            axis = self.axis_by_name[descriptor.name]
            specs = tuple(
                (operation, int(self.operation_offsets[operation._identity][descriptor.name]))
                for operation in operations(current)
                if int(self.operation_offsets.get(operation._identity, {}).get(
                    descriptor.name, 0
                ) or 0) > 0
            )
            if not specs:
                continue
            loop = find_loop(current, axis)
            current = pipeline(current, loop.node, specs)
        return current

    def _operation_runs_ahead(self, operation):
        descriptor = self.operation_operand.get(operation._identity)
        return (
            isinstance(operation, Movement)
            and operation.op is DS_LOAD
            and descriptor is not None
            and int(self.schedule.want(descriptor) or 0) > 0
        )

    def _read_retiming(self, operation):
        identity = operation._identity
        cached = self._read_retiming_cache.get(identity)
        if cached is not None:
            return cached
        descriptor = self.operation_operand.get(operation._identity)
        if descriptor is None or not self._operation_runs_ahead(operation):
            result = 0, 1, 0, {}
            self._read_retiming_cache[identity] = result
            return result
        groups = self.operation_groups.get(operation._identity)
        wanted = self.schedule.want(descriptor)
        depth = min(
            self.schedule.steps(descriptor, group, wanted)
            for group in (groups or descriptor.fragment.groups())
        )
        advance, strides, span, extents = _readahead_shift(
            self.theta,
            descriptor,
            depth,
            self.depths,
            groups=groups,
            plans=self.schedule,
            split_axes=self._refill_split_axes(descriptor),
        )
        coverage = geometry.read_coverage(self.theta, descriptor)
        position = Expr.constant(0)
        for name, coefficient in strides.items():
            axis = self.axis_by_name[name]
            position = position + coefficient * (
                axis // max(1, int(coverage.get(name, 1)))
            )
        shifted = position + int(advance)
        replacements = {}
        for name, stride in strides.items():
            axis = self.axis_by_name[name]
            extent = max(1, int(extents.get(name, 1)))
            fold = max(1, int(coverage.get(name, 1)))
            digit = (shifted // max(1, int(stride))) % extent
            replacements[axis] = fold * digit if fold > 1 else digit
        outer = self.theta.reduction_chunk_mode()
        if outer is not None and outer.name in self.axis_by_name:
            axis = self.axis_by_name[outer.name]
            replacements[axis] = axis + shifted // max(1, int(span))
        result = int(advance), max(1, int(span)), position, replacements
        self._read_retiming_cache[identity] = result
        return result

    @cached_property
    def _read_retiming_cache(self):
        return {}

    def _apply_inner_shifts(self, program):
        current = program
        for operation in tuple(operations(current)):
            advance, _span, _position, replacements = self._read_retiming(
                operation
            )
            if advance:
                current = rewrite_operation(
                    current,
                    operation,
                    lambda node, replacements=replacements: substitute_operation(
                        node,
                        replacements,
                    ),
                )
        return current

    def _prefetch_order_key(self, operation):
        descriptor = self.operation_operand[operation._identity]
        tile = operation.transfers[0].local_tile
        by_axis = {
            axis.name: expression.constant_value
            for axis, expression in zip(tile.operand.axes, tile.indices)
        }
        coordinate = tuple(
            int(by_axis.get(axis.name) or 0)
            for axis in self.theta.inner_axes()
        )
        return (
            coordinate,
            self.copy_rank.get(descriptor.name, len(self.copy_rank)),
            geometry.frag_regs(self.theta, descriptor),
            self._operand_order[descriptor.name],
        )

    def _copy_order_key(self, operation):
        coordinates = []
        for transfer in operation.transfers:
            by_axis = {
                axis.name: expression.constant_value
                for axis, expression in zip(
                    transfer.local_tile.operand.axes,
                    transfer.local_tile.indices,
                )
            }
            coordinates.append(tuple(
                int(by_axis.get(axis.name) or 0)
                for axis in self.theta.ord
            ))
        unit = tuple(
            transfer.local_tile.operand.name
            for transfer in operation.transfers
        )
        return (
            min(coordinates),
            min(self.copy_rank.get(name, len(self.copy_rank)) for name in unit),
            sum(
                geometry.operand_tile_bytes(self.theta, self.theta.op(name))
                // max(1, self.theta.op(name).split)
                for name in unit
            ),
            min(self._operand_order[name] for name in unit),
        )

    def _fill_reads(self):
        events = []
        axis_names = tuple(axis.name for axis in self.theta.inner_axes())
        for descriptor in self.read_operands:
            hop_coverage = descriptor.trajectory.fragment_fill.coverage
            coverage = (
                geometry.coverage_factors(
                    self.theta, descriptor, hop_coverage
                )
                if hop_coverage is not None else {}
            )
            seen_carriers = set()
            coordinates = preloaded_tiles(
                self.theta,
                descriptor,
                self.schedule.want(descriptor),
                self.depths,
                self.schedule,
            )
            operations_for_operand = self._reads_for_operand(descriptor)
            for ordinal, coordinate in enumerate(coordinates):
                carrier = tuple(
                    (
                        name,
                        int(coordinate.get(name, 0))
                        // max(1, int(coverage.get(name, 1))),
                    )
                    for name in axis_names
                )
                # The per-axis divisors only name the merge while a group lines up with one
                # axis; the expression answers whatever digits the nest is cut into.
                merged = geometry.coverage_carrier_of(
                    self.theta, descriptor, hop_coverage, coordinate
                )
                if merged is not None:
                    carrier = tuple(
                        (name, value) for name, value in carrier
                        if name not in dict(
                            geometry.coverage_candidate_axes(self.theta, descriptor)
                        )
                    ) + (("<merge>", merged),)
                if carrier in seen_carriers:
                    continue
                seen_carriers.add(carrier)
                try:
                    group = geometry.group_index(
                        self.theta,
                        descriptor,
                        coordinate,
                    )
                except Exception:
                    group = 0
                group = min(max(0, int(group)), len(operations_for_operand) - 1)
                operation = substitute_operation(
                    operations_for_operand[group],
                    {
                        self.axis_by_name[name]: value
                        for name, value in coordinate.items()
                        if name in self.axis_by_name
                    },
                )
                use = tuple(int(coordinate.get(name, 0)) for name in axis_names)
                groups = tuple(descriptor.fragment.groups()) or ("g0",)
                width = min(
                    max(1, int(self.depths.get(descriptor.name, group)))
                    for group in groups
                )
                events.append((
                    use,
                    self.copy_rank.get(descriptor.name, len(self.copy_rank)),
                    geometry.frag_regs(self.theta, descriptor),
                    0,
                    width,
                    self._operand_order[descriptor.name],
                    ordinal,
                    operation,
                ))
        events.sort(key=lambda event: event[:-1])
        return tuple(event[-1] for event in events)

    @staticmethod
    def _guard_value(predicate, axis):
        if not isinstance(predicate, Compare) or predicate.op != "==":
            return None
        axis_expression = axis._as_expr()
        if expr_equivalent(predicate.lhs, axis_expression):
            return predicate.rhs.constant_value
        if expr_equivalent(predicate.rhs, axis_expression):
            return predicate.lhs.constant_value
        return None

    def _simplify_short_guards(self, program, selected_operations):
        identities = {
            operation._identity
            for operation in selected_operations
        }

        def selected(nodes):
            return [
                node for node in walk(nodes)
                if isinstance(node, (Movement, Compute))
                and node._identity in identities
            ]

        def edit_body(body, active=None):
            output = []
            current = active
            for node in body:
                if isinstance(node, Region):
                    current = node.tag
                    output.append(node)
                    continue
                if isinstance(node, Loop):
                    node.body = edit_body(node.body, current)
                elif isinstance(node, Cond):
                    node.then_body = edit_body(node.then_body, current)
                    node.else_body = edit_body(node.else_body, current)
                    then_selected = selected(node.then_body)
                    else_selected = selected(node.else_body)
                    if (
                        current is SHORT
                        and then_selected
                        and else_selected
                        and {
                            operation._identity
                            for operation in then_selected
                        } == {
                            operation._identity
                            for operation in else_selected
                        }
                    ):
                        output.extend(node.then_body)
                        continue
                    predicate = node.pred
                    if current is SHORT and then_selected:
                        active_ids = set()
                        for operation in then_selected:
                            if isinstance(operation, Movement):
                                coordinates = {}
                                for index, transfer in enumerate(
                                    operation.transfers
                                ):
                                    for tile in (
                                        transfer.local_tile,
                                        operation.effect_for(index).tile,
                                    ):
                                        for coordinate, expression in enumerate(
                                            tile.indices
                                        ):
                                            coordinates.setdefault(
                                                (tile.operand, coordinate),
                                                [],
                                            ).append(expression)
                                for expressions in coordinates.values():
                                    free_axes = {
                                        id(axis): axis
                                        for expression in expressions
                                        for axis in expression.free_axes()
                                    }
                                    for axis_id, axis in free_axes.items():
                                        extent = axis.extent.constant_value
                                        if extent is None:
                                            active_ids.add(axis_id)
                                            continue
                                        signatures = []
                                        for value in range(int(extent)):
                                            environment = {
                                                other: 0
                                                for other in free_axes.values()
                                            }
                                            environment[axis] = value
                                            signatures.append(tuple(sorted(
                                                expression.evaluate(environment)
                                                for expression in expressions
                                            )))
                                        if any(
                                            signature != signatures[0]
                                            for signature in signatures[1:]
                                        ):
                                            active_ids.add(axis_id)
                            else:
                                active_ids.update(
                                    id(axis)
                                    for tile in (
                                        operation.reads + operation.writes
                                    )
                                    for expression in tile.indices
                                    for axis in expression.free_axes()
                                )
                        guards = tuple(
                            axis for axis in predicate.free_axes()
                            if id(axis) not in active_ids
                        )
                        bare = tuple(
                            axis for axis in guards
                            if self._guard_value(predicate, axis) is not None
                        )
                        if len(bare) == 1:
                            predicate = bare[0] == 0
                    node.pred = predicate
                elif isinstance(node, Let):
                    node.body = edit_body(node.body, current)
                elif isinstance(node, Switch):
                    node.cases = tuple(
                        (value, edit_body(case, current))
                        for value, case in node.cases
                    )
                    node.otherwise = edit_body(node.otherwise, current)
                output.append(node)
            return tuple(output)

        return program.with_body(edit_body(program.body), check=False)

    @staticmethod
    def _replace_operation_units(body, replacements):
        output = []
        for node in body:
            identities = {
                nested._identity
                for nested in walk((node,))
                if isinstance(nested, (Movement, Compute))
            }
            selected = identities & replacements.keys()
            if isinstance(node, Cond) and len(identities) == 1 and selected:
                output.append(replacements[next(iter(selected))])
            elif isinstance(node, (Movement, Compute)) \
                    and node._identity in replacements:
                output.append(replacements[node._identity])
            elif isinstance(node, Loop):
                node.body = _Decoder._replace_operation_units(
                    node.body,
                    replacements,
                )
                output.append(node)
            elif isinstance(node, Cond):
                node.then_body = _Decoder._replace_operation_units(
                    node.then_body,
                    replacements,
                )
                node.else_body = _Decoder._replace_operation_units(
                    node.else_body,
                    replacements,
                )
                output.append(node)
            elif isinstance(node, Let):
                node.body = _Decoder._replace_operation_units(
                    node.body,
                    replacements,
                )
                output.append(node)
            elif isinstance(node, Switch):
                node.cases = tuple(
                    (
                        value,
                        _Decoder._replace_operation_units(
                            case,
                            replacements,
                        ),
                    )
                    for value, case in node.cases
                )
                node.otherwise = _Decoder._replace_operation_units(
                    node.otherwise,
                    replacements,
                )
                output.append(node)
            else:
                output.append(node)
        return tuple(output)

    def _rewrite_last_drain(self, program, replacements):
        candidates = []

        def visit(body, active=None):
            current = active
            for node in body:
                if isinstance(node, Region):
                    current = node.tag
                    continue
                if current is DRAIN and isinstance(node, Let):
                    candidates.append(node)
                if isinstance(node, (Loop, Let)):
                    visit(node.body, current)
                elif isinstance(node, Cond):
                    visit(node.then_body, current)
                    visit(node.else_body, current)
                elif isinstance(node, Switch):
                    for _value, case in node.cases:
                        visit(case, current)
                    visit(node.otherwise, current)

        visit(program.body)
        if not candidates:
            return program
        target = candidates[-1]
        replacement = Let(
            target.axis,
            target.value,
            self._replace_operation_units(target.body, dict(replacements)),
        )
        return replace(program, target, (replacement,))

    def _has_three_half_ring(self, copies):
        if copies != 3:
            return False
        for operand in self.read_operands:
            if not geometry.vgpr_subdivided(self.theta, operand):
                continue
            for group in operand.fragment.groups():
                buffers = geometry.group_ring_depth(
                    self.theta,
                    operand,
                    group,
                    self.depths,
                )
                positions = geometry.ring_positions(
                    self.theta,
                    operand,
                    group,
                    buffers,
                )
                if buffers == 3 and positions % buffers:
                    return True
        return False

    def _unroll_half_plr_shape(self, program, copies):
        """Expose the three HalfPLR rotations around one unrolled WMMA shape."""

        if not self._has_three_half_ring(copies):
            return program
        copy_axis = next(
            (
                axis for axis in program.axes
                if axis.name == "_steady_copy"
            ),
            None,
        )
        if copy_axis is None:
            raise RuntimeError("three-half ring requires a steady-copy axis")
        copy_steps = tuple(
            node for node in walk(program)
            if isinstance(node, Let) and node.axis is copy_axis
        )
        if len(copy_steps) != copies:
            raise RuntimeError(
                "three-half ring requires one Let per steady copy"
            )

        summation = set(geometry.summation_names(self.theta))
        first_body = copy_steps[0].body
        reduction_axes = tuple(
            self.axis_by_name[axis.name]
            for axis in self.theta.inner_axes()
            if axis.name in summation
        )
        if not reduction_axes:
            shape_loops = []
            seen = set()
            for node in walk(first_body):
                if (
                    isinstance(node, Loop)
                    and node.lo.constant_value is not None
                    and node.hi.constant_value is not None
                    and id(node) not in seen
                ):
                    seen.add(id(node))
                    shape_loops.append(node)
            if not shape_loops:
                raise RuntimeError("three-half ring has no finite shape Loop")
            target = shape_loops[0]
            residue = 2 * copy_axis % 3
            dispatch = Switch(
                residue,
                tuple((value, (target,)) for value in range(3)),
            )
            program = replace(program, target, (dispatch,))
            for loop in reversed(shape_loops):
                program = unroll(program, loop)
            return program

        free_loops = []
        seen = set()
        for node in walk(first_body):
            if (
                isinstance(node, Loop)
                and node.axis.name not in summation
                and node.lo.constant_value is not None
                and node.hi.constant_value is not None
                and id(node) not in seen
            ):
                seen.add(id(node))
                free_loops.append(node)
        for loop in reversed(free_loops):
            program = unroll(program, loop)

        reduction_loops = tuple(
            node for node in walk(copy_steps[0].body)
            if isinstance(node, Loop)
            # BY IDENTITY, as the selection just below does: `in` compares with `==`, and an
            # Axis builds a PREDICATE from that, which has no truth value.
            and any(node.axis is axis for axis in reduction_axes)
        )
        target = next(
            (
                node for axis in reversed(reduction_axes)
                for node in reduction_loops
                if node.axis is axis
            ),
            None,
        )
        if target is None:
            raise RuntimeError("three-half ring has no reduction shape Loop")

        loop_iters = 1
        position = Expr.constant(0)
        stride = 1
        for axis in reversed(reduction_axes):
            position = position + stride * axis
            extent = int(axis.extent.constant_value)
            stride *= max(1, extent)
            loop_iters *= max(1, extent)
        residue = 2 * (copy_axis * loop_iters + position) % 3
        dispatch = Switch(
            residue,
            tuple((value, target.body) for value in range(3)),
        )
        return replace(
            program,
            target,
            (
                Loop(
                    target.axis,
                    target.lo,
                    target.hi,
                    (dispatch,),
                ),
            ),
        )

    def _tile_coordinate(self, tile):
        environment = {
            key: 0
            for axis in self.axes
            for key in (axis, axis.name)
        }
        environment.update({param: 0 for param in self.params})
        environment.update({param.name: 0 for param in self.params})
        return {
            axis.name: int(index.evaluate(environment))
            for axis, index in zip(tile.operand.axes, tile.indices)
        }

    def _register_occurrence(
        self,
        tile,
        *,
        placement_environment=None,
        prefetch_steps=0,
        groups=None,
    ):
        descriptor = self.theta.op(tile.operand.name)
        coordinate = self._tile_coordinate(tile)
        bindings = {
            getattr(axis, "name", axis): int(value)
            for axis, value in (placement_environment or {}).items()
        }
        cache_key = (
            descriptor.name,
            tuple(sorted(coordinate.items())),
            tuple(sorted(bindings.items())),
            int(prefetch_steps),
            tuple(groups or ()),
        )
        cached = self._register_occurrence_cache.get(cache_key)
        if cached is not None:
            return cached
        labels = tuple(descriptor.fragment.groups()) or ("g0",)
        group_number = geometry.group_index(self.theta, descriptor, coordinate)
        group_number = min(max(0, int(group_number)), len(labels) - 1)
        group = labels[group_number]
        buffers = geometry.group_ring_depth(
            self.theta, descriptor, group, self.depths)
        if prefetch_steps:
            slots, _source = _read_placement(
                self.theta,
                descriptor,
                self.depths,
                prefetch_steps=prefetch_steps,
                groups=groups or (group,),
                plans=self.schedule,
            )
            expression = slots[0][1]
            for axis in expression.free_axes():
                value = bindings.get(axis, bindings.get(axis.name, 0))
                bindings[axis] = value
                bindings[axis.name] = value
            slot = expression.evaluate(bindings)
        else:
            slot = geometry.ring_slot(
                self.theta, descriptor, group, buffers).evaluate(coordinate)
        unit = geometry.unit_tile_index(self.theta, descriptor, coordinate)

        varying = geometry.varying_axes(self.theta, descriptor)
        strides, span = geometry.axis_strides(
            self.theta, varying, geometry.transfer_extents(self.theta, descriptor))
        position = sum(int(strides[name]) * int(coordinate.get(name, 0))
                       for name in strides)
        outer = self.theta.summation_chunk_name("iter")
        ordinal = int(coordinate.get(outer, 0)) * max(1, int(span)) + position
        value = (
            int(coordinate.get(outer, 0)),
            tuple((name, int(coordinate.get(name, 0))) for name in varying),
        )
        occurrence = (descriptor.name, group, int(slot), int(unit)), value, ordinal
        self._register_occurrence_cache[cache_key] = occurrence
        return occurrence

    def _schedule_refill_run(self, operations):
        """Stable occurrence schedule satisfying physical-register RAW/WAR edges."""
        units = tuple(operations)
        if not self._needs_refill_schedule:
            return units

        def operation_of(node):
            environment = {}
            while isinstance(node, Let) and len(node.body) == 1:
                value = node.value.constant_value
                if value is not None:
                    environment[node.axis] = value
                    environment[node.axis.name] = value
                node = node.body[0]
            return node, environment

        unpacked = tuple(operation_of(unit) for unit in units)
        operations = tuple(item[0] for item in unpacked)
        environments = tuple(item[1] for item in unpacked)

        edges = [set() for _operation in operations]
        users = defaultdict(lambda: defaultdict(list))
        ordinals = defaultdict(dict)
        reads = []
        resident = {}
        previous_output = {}
        compute_predecessor = {}
        requirements = defaultdict(list)
        wrap_edges = set()
        hard_edges = set()

        def add_edge(source, target, *, wrap=False):
            if source != target:
                edges[source].add(target)
                if wrap:
                    wrap_edges.add((source, target))
                else:
                    hard_edges.add((source, target))

        for index, operation in enumerate(operations):
            if isinstance(operation, Compute):
                for tile in operation.reads:
                    descriptor = self.theta.op(tile.operand.name)
                    if descriptor.fragment is None:
                        continue
                    key, value, ordinal = self._register_occurrence(tile)
                    users[key][value].append(index)
                    requirements[index].append((key, value))
                    ordinals[key][value] = ordinal
                    resident.setdefault(key, value)
                output = operation.writes[0] if operation.writes else None
                if output is not None:
                    coordinate = self._tile_coordinate(output)
                    output_key = tuple(sorted(coordinate.items()))
                    if output_key in previous_output:
                        add_edge(previous_output[output_key], index)
                        compute_predecessor[index] = previous_output[output_key]
                    previous_output[output_key] = index
            elif isinstance(operation, Movement) and operation.op is DS_LOAD:
                definitions = []
                for transfer in operation.transfers:
                    descriptor = self.operation_operand[operation._identity]
                    groups = self.operation_groups.get(operation._identity)
                    wanted = self.schedule.want(descriptor)
                    depth = min(
                        self.schedule.steps(descriptor, group, wanted)
                        for group in (groups or descriptor.fragment.groups())
                    )
                    key, value, ordinal = self._register_occurrence(
                        transfer.local_tile,
                        placement_environment=environments[index],
                        prefetch_steps=depth,
                        groups=groups,
                    )
                    definitions.append((key, value, ordinal, resident.get(key)))
                    ordinals[key][value] = ordinal
                    resident[key] = value
                reads.append((index, tuple(definitions)))

        # A VALUE CARRIED INTO THE BLOCK is already live when the block starts, so no read here
        # defines it and the WAR edge against its users is not found by comparing a read with
        # the value it replaces.  Its users must still precede that key's first refill.
        first_read, defined = {}, defaultdict(set)
        for read_index, definitions in reads:
            for key, value, _ordinal, _old_value in definitions:
                first_read.setdefault(key, read_index)
                defined[key].add(value)
        carried = [
            (user, first_read[key])
            for key, values in users.items() if key in first_read
            for value, positions in values.items() if value not in defined[key]
            for user in positions if user > first_read[key]
        ]

        # A REFILL OVERWRITES THE WHOLE REGISTER, so what it may not land between is the first
        # and last user of the KEY.  Asking per value lets a folded read -- one fill delivering
        # several tiles -- slip between two of its own tiles, each of which brackets it on only
        # one side.
        span_of = {key: [min(flat), max(flat)]
                   for key, values in users.items()
                   for flat in [[position for positions in values.values()
                                 for position in positions]]
                   if flat}
        program_order_has_no_apparent_hazard = not carried and not any(
            span[0] < read_index < span[1]
            for read_index, definitions in reads
            for key, _value, _ordinal, _old_value in definitions
            for span in [span_of.get(key)]
            if span
        )

        for user, read_index in carried:
            add_edge(user, read_index)

        define_index = {}
        for read_index, definitions in reads:
            for key, value, _ordinal, _old_value in definitions:
                define_index.setdefault((key, value), read_index)

        reads_by_key = defaultdict(list)
        for read_index, definitions in reads:
            for key, value, ordinal, old_value in definitions:
                reads_by_key[key].append((read_index, value))
                for user in users[key].get(value, ()):
                    add_edge(read_index, user)
                # AND IT OVERWRITES THE WHOLE REGISTER, so every other value still held must be
                # read out first -- unless a later read is the one that supplies it.
                for other, positions in users[key].items():
                    if other == value or define_index.get((key, other), read_index) > read_index:
                        continue
                    for user in positions:
                        if user > read_index:
                            add_edge(user, read_index)
                if old_value is not None and old_value != value:
                    for user in users[key].get(old_value, ()):
                        add_edge(user, read_index)
                candidates = [
                    (candidate_ordinal, candidate)
                    for candidate, candidate_ordinal in ordinals[key].items()
                    if candidate != value and users[key].get(candidate)
                ]
                if candidates:
                    lower = [item for item in candidates if item[0] < ordinal]
                    _previous_ordinal, previous = max(
                        lower or candidates, key=lambda item: item[0])
                    for user in users[key].get(previous, ()):
                        add_edge(user, read_index, wrap=not lower)

        for key_reads in reads_by_key.values():
            for (left, _left_value), (right, _right_value) in zip(
                    key_reads, key_reads[1:]):
                add_edge(left, right)

        read_definitions = dict(reads)
        requirements = {
            index: tuple(dict.fromkeys(values))
            for index, values in requirements.items()
        }
        read_writes = {}
        for read_index, definitions in reads:
            writes = defaultdict(set)
            for key, value, _ordinal, _old_value in definitions:
                writes[key].add(value)
            read_writes[read_index] = {
                key: frozenset(values) for key, values in writes.items()
            }

        def entry_state():
            state = {}
            for key, values in users.items():
                entering = []
                for value, value_users in values.items():
                    if not value_users:
                        continue
                    first_user = min(value_users)
                    defining_read = define_index.get((key, value))
                    if defining_read is None or defining_read > first_user:
                        entering.append((first_user, value))
                if not entering:
                    continue
                _first, seed = min(entering, key=lambda item: item[0])
                descriptor = self.theta.op(key[0])
                coverage = descriptor.trajectory.fragment_fill.coverage
                if coverage is None:
                    state[key] = frozenset((seed,))
                    continue
                seed_trip, seed_coord = seed
                seed_carrier = geometry.coverage_carrier_of(
                    self.theta, descriptor, coverage, dict(seed_coord))
                state[key] = frozenset(
                    value for _position, value in entering
                    if value[0] == seed_trip
                    and geometry.coverage_carrier_of(
                        self.theta, descriptor, coverage, dict(value[1]))
                    == seed_carrier
                )
            return state

        def order_reads_own_values(order):
            state = entry_state()
            for index in order:
                if index in read_writes:
                    state.update(read_writes[index])
                elif isinstance(operations[index], Compute):
                    if any(
                        value not in state.get(key, ())
                        for key, value in requirements[index]
                    ):
                        return False
            return True

        if (
            program_order_has_no_apparent_hazard
            and order_reads_own_values(range(len(operations)))
        ):
            return None

        def stateful_order():
            """Find a value-safe order one register-fill transition at a time."""
            all_computes = frozenset(
                index for index, operation in enumerate(operations)
                if isinstance(operation, Compute)
            )

            producers = defaultdict(list)
            for read_index, writes in read_writes.items():
                for key, values in writes.items():
                    for value in values:
                        producers[(key, value)].append(read_index)

            def freeze(state):
                return tuple(sorted(
                    (key, tuple(sorted(values))) for key, values in state.items()
                ))

            def thaw(frozen):
                return {key: frozenset(values) for key, values in frozen}

            @lru_cache(maxsize=None)
            def search(pending_reads, pending_computes, frozen_state):
                pending_reads = frozenset(pending_reads)
                pending_computes = frozenset(pending_computes)
                state = thaw(frozen_state)
                emitted = all_computes - pending_computes

                prefix = []
                while True:
                    ready = [
                        index for index in pending_computes
                        if compute_predecessor.get(index) in emitted
                        or index not in compute_predecessor
                        if all(value in state.get(key, ())
                               for key, value in requirements[index])
                    ]
                    if not ready:
                        break
                    index = min(ready)
                    prefix.append(index)
                    emitted = emitted | {index}
                    pending_computes = pending_computes - {index}

                if not pending_computes:
                    return tuple(prefix) + tuple(sorted(pending_reads))

                consumers = sorted(
                    index for index in pending_computes
                    if compute_predecessor.get(index) in emitted
                    or index not in compute_predecessor
                )
                missing = {
                    need
                    for consumer in consumers
                    for need in requirements[consumer]
                    if need[1] not in state.get(need[0], ())
                }
                candidates = {
                    read_index
                    for need in missing
                    for read_index in producers.get(need, ())
                    if read_index in pending_reads
                }
                # Reads with identical physical writes are interchangeable in this state model.
                # Retain one representative so restoring copies do not multiply the search.
                by_signature = {}
                for read_index in sorted(candidates):
                    signature = tuple(sorted(read_writes[read_index].items()))
                    by_signature.setdefault(signature, read_index)

                branches = {}
                for read_index in by_signature.values():
                    trial = dict(state)
                    clobbered = set()
                    for key, values in read_writes[read_index].items():
                        held = trial.get(key, frozenset())
                        clobbered.update((key, value) for value in held - values)
                        trial[key] = values

                    restorable = 0
                    legal = True
                    for key, value in clobbered:
                        if not any(index in pending_computes
                                   for index in users[key].get(value, ())):
                            continue
                        restores = [
                            index for index in producers.get((key, value), ())
                            if index in pending_reads and index != read_index
                        ]
                        if not restores:
                            legal = False
                            break
                        restorable += 1
                    if not legal:
                        continue

                    newly_ready = sum(
                        1 for index in consumers
                        if all(value in trial.get(key, ())
                               for key, value in requirements[index])
                    )
                    score = (
                        restorable,
                        -newly_ready,
                        len(read_writes[read_index]),
                        read_index,
                    )
                    branches.setdefault(
                        (read_index, freeze(trial)),
                        score,
                    )

                for (read_index, trial), _score in sorted(
                    branches.items(), key=lambda item: item[1]
                ):
                    suffix = search(
                        pending_reads - {read_index},
                        pending_computes,
                        trial,
                    )
                    if suffix is not None:
                        return tuple(prefix) + (read_index,) + suffix
                return None

            return search(
                frozenset(read_definitions),
                all_computes,
                freeze(entry_state()),
            )

        indegree = [0] * len(operations)
        for source in range(len(operations)):
            for target in edges[source]:
                indegree[target] += 1
        ready = []
        for index, degree in enumerate(indegree):
            if degree == 0:
                priority = 0 if isinstance(operations[index], Movement) else 1
                heapq.heappush(ready, (priority, index))
        ordered = []
        while ready:
            _priority, index = heapq.heappop(ready)
            ordered.append(index)
            for target in sorted(edges[index]):
                indegree[target] -= 1
                if indegree[target] == 0:
                    priority = 0 if isinstance(operations[target], Movement) else 1
                    heapq.heappush(ready, (priority, target))
        if len(ordered) != len(operations) and wrap_edges:
            for source, target in wrap_edges - hard_edges:
                edges[source].discard(target)
            indegree = [0] * len(operations)
            for source in range(len(operations)):
                for target in edges[source]:
                    indegree[target] += 1
            ready = []
            for index, degree in enumerate(indegree):
                if degree == 0:
                    priority = 0 if isinstance(operations[index], Movement) else 1
                    heapq.heappush(ready, (priority, index))
            ordered = []
            while ready:
                _priority, index = heapq.heappop(ready)
                ordered.append(index)
                for target in sorted(edges[index]):
                    indegree[target] -= 1
                    if indegree[target] == 0:
                        priority = 0 if isinstance(operations[target], Movement) else 1
                        heapq.heappush(ready, (priority, target))
        if len(ordered) != len(operations):
            ordered = list(range(len(units)))
            while True:
                positions = {
                    operation_index: position
                    for position, operation_index in enumerate(ordered)
                }
                deferred = False
                for read_index, definitions in reads:
                    read_position = positions[read_index]
                    last_use = max(
                        (
                            max(positions[user] for user in value_users)
                            for key, _value, _ordinal, _old_value in definitions
                            for value_users in users[key].values()
                            if value_users
                            and min(positions[user] for user in value_users)
                            < read_position
                            < max(positions[user] for user in value_users)
                        ),
                        default=read_position,
                    )
                    if last_use <= read_position:
                        continue
                    ordered.pop(read_position)
                    ordered.insert(last_use, read_index)
                    deferred = True
                    break
                if not deferred:
                    break
        if not order_reads_own_values(ordered):
            repaired = stateful_order()
            if repaired is None:
                raise RuntimeError(
                    "no value-safe refill schedule for this LoopOrder and register-ring shape"
                )
            ordered = list(repaired)
        return (
            None
            if ordered == list(range(len(units)))
            else tuple(units[index] for index in ordered)
        )

    def build(self, *, verify=True):
        if not isinstance(verify, bool):
            raise TypeError("decode verification flag must be a bool")
        iteration_tree = self._iteration_tree()
        seed = Program(
            tuple(self.params),
            tuple(self.axes),
            tuple(self.operands.values()),
            (),
            self.agents,
        )

        def insert_steady(program):
            return append(program, iteration_tree)

        program = compose(
            insert_steady,
            self._apply_inner_shifts,
            self._apply_pipelines,
        )(seed)
        if self.theta.suppress_no_load_loop:
            program = _drop_drain(program)
        shifted = {
            operation._identity: operation
            for operation in operations(program)
            if isinstance(operation, Movement)
            and operation.op is DS_LOAD
        }
        suppressed = {
            identity: self._suppressed_read(operation)
            for identity, operation in shifted.items()
            if self._operation_runs_ahead(operation)
        }
        if suppressed:
            program = self._rewrite_last_drain(
                program,
                suppressed,
            )
        program = _rewrite_region(
            program,
            SHORT,
            {
                operation._identity: operation
                for operations_for_operand in self._read_cache.values()
                for operation in operations_for_operand
            },
        )
        program = self._simplify_short_guards(
            program,
            tuple(
                operation
                for operations_for_operand in self._read_cache.values()
                for operation in operations_for_operand
            ),
        )
        program = _hoist_region(
            program,
            regions=SHORT,
            operations=tuple(
                operation
                for operations_for_operand in self._read_cache.values()
                for operation in operations_for_operand
            ),
        )
        program = _hoist_region(
            program,
            regions=SHORT,
            operations=tuple(
                operation for operation in operations(program)
                if isinstance(operation, Movement)
                and operation.op is TENSOR_LOAD
            ),
        )
        fills = self._fill_reads()
        if fills:
            program = _append_region(program, PROLOGUE, fills)
        program = _unroll_region(
            program,
            region=PROLOGUE,
            selector=lambda operation: (
                isinstance(operation, Movement)
                and operation.op is DS_LOAD
            ),
            key=self._prefetch_order_key,
        )
        program = _defer_loops(
            program,
            regions=STEADY,
            operations=tuple(
                operation for operation in operations(program)
                if isinstance(operation, Movement)
                and operation.op is TENSOR_LOAD
                and not any(
                    transfer.local_tile.operand.name in self.copy_first
                    for transfer in operation.transfers
                )
            ),
        )
        program = _unroll_runs(
            program,
            regions=(PROLOGUE, STEADY, DRAIN, SHORT),
            selector=lambda operation: (
                isinstance(operation, Movement)
                and operation.op is TENSOR_LOAD
            ),
            key=self._copy_order_key,
        )
        steady_copies = max(1, int(geometry.ring_trip_copies(
            self.theta,
            self.depths,
        )))
        program = _repeat_steady(
            program,
            steady_copies,
        )
        program = self._unroll_half_plr_shape(program, steady_copies)
        if self._needs_refill_schedule:
            program = _schedule_runs(
                program,
                regions=(STEADY, DRAIN),
                selector=lambda operation: (
                    isinstance(operation, Compute)
                    or (
                        isinstance(operation, Movement)
                        and operation.op is DS_LOAD
                    )
                ),
                schedule=self._schedule_refill_run,
            )
        if not any(isinstance(node, Region) for node in walk(program)):
            program = program.with_body(
                (Region(STEADY), *program.body),
                check=False,
            )
        if verify:
            program.check()
        final_reads = tuple(
            operation for operation in operations(program)
            if isinstance(operation, Movement)
            and operation.op is DS_LOAD
        )
        read_prefetch = {
            operation._identity: int(
                self.schedule.want(
                    self.operation_operand[operation._identity]
                ) or 0
            )
            for operation in final_reads
        }
        read_advances = {
            operation._identity: int(self._read_retiming(operation)[0])
            for operation in final_reads
        }
        read_issue_bindings = {}
        for operation in final_reads:
            descriptor = self.operation_operand[operation._identity]
            replacements = self._read_retiming(operation)[3]
            read_issue_bindings[operation._identity] = tuple(
                (
                    self.axis_by_name[name],
                    replacements.get(
                        self.axis_by_name[name],
                        Expr.axis_value(self.axis_by_name[name]),
                    ),
                )
                for name in self._refill_split_axes(descriptor)
            )
        read_signatures = {}
        for operation in final_reads:
            read_signatures.setdefault(
                operation._identity,
                set(),
            ).add(ThetaTargetProfile._read_signature(operation))
        return DecodedSchedule(
            program,
            ThetaTargetProfile(
                self.theta,
                self.depths,
                self.schedule,
                read_prefetch,
                read_advances,
                read_issue_bindings,
                {
                    identity: frozenset(signatures)
                    for identity, signatures in read_signatures.items()
                },
                frozenset(
                    operand
                    for operand, _group in self._register_inplace
                ),
                self._shared_inplace,
                self.copy_first,
            ),
        )


def decode_theta(theta, *, verify=True) -> DecodedSchedule:
    """Build a schedule, checking its Program unless the caller already did."""

    return _Decoder(theta).build(verify=verify)
