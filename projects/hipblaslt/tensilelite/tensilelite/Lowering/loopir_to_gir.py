# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Direct LoopIR Program to existing GIR conversion.

This module performs representation conversion and CFG construction only.
Scheduling and logical dependence discovery are completed before conversion.
"""

from __future__ import annotations

import itertools

from dataclasses import dataclass, field, replace
from typing import Mapping, NamedTuple, Optional

from ..LoopModel.loopir import (
    DS_LOAD,
    IMMEDIATE,
    REGISTER,
    TENSOR_LOAD,
    Compute,
    Cond,
    Let,
    Loop,
    Movement,
    Program as LoopProgram,
    Region,
    Switch,
    dependence_logical_tile,
    dependences,
    expr_equivalent,
    occurrences,
    operations,
    required_dependences,
)
from .gir.edge_state import (
    Absolute,
    EdgeSemantics,
    Relative,
    rederive_edge_state,
)
from .gir.nodes import (
    BlockRole,
    Gen,
    Mma,
    Move,
    AbsolutePhase,
    Program,
    Ref,
    RelativePhase,
    Tile,
    covered_coords,
    terminator_targets,
)
from .gir.render import gir_counts, render_gir


@dataclass(frozen=True)
class _FlatOperation:
    operation: Movement | Compute
    environment: tuple
    loop_carried: bool = False


@dataclass(frozen=True)
class _DependencyEndpoint:
    """Existing GIR dependency payload spelling, built from a derived Effect."""

    op: object
    at: str
    role: str = ""
    gen: tuple = ()

    def render(self):
        operand = "+".join(self.op) if isinstance(self.op, tuple) else self.op
        result = f"{operand}@{self.at}" if not self.role \
            else f"{operand}:{self.at}:{self.role}"
        if self.gen:
            result += ":" + ":".join(self.gen)
        return result

    __str__ = render


def _evaluate(expression, environment):
    try:
        return expression.evaluate(environment)
    except KeyError:
        return None


def _flatten(nodes, environment, output, symbolic_loops, loop_carried=False):
    for node in nodes:
        if isinstance(node, Region):
            continue
        if isinstance(node, (Movement, Compute)):
            output.append(_FlatOperation(
                node, tuple(environment.items()), loop_carried,
            ))
            continue
        if isinstance(node, Let):
            value = _evaluate(node.value, environment)
            nested = dict(environment)
            nested[node.axis] = 0 if value is None else value
            _flatten(node.body, nested, output, symbolic_loops, loop_carried)
            continue
        if isinstance(node, Loop):
            lower = _evaluate(node.lo, environment)
            upper = _evaluate(node.hi, environment)
            if lower is not None and upper is not None:
                for value in range(lower, upper):
                    nested = dict(environment)
                    nested[node.axis] = value
                    _flatten(
                        node.body, nested, output, symbolic_loops, loop_carried,
                    )
            else:
                symbolic_loops.append(node)
                nested = dict(environment)
                nested[node.axis] = 0
                _flatten(node.body, nested, output, symbolic_loops, True)
            continue
        if isinstance(node, Cond):
            verdict = node.pred.evaluate(environment)
            if verdict is None:
                raise RuntimeError(
                    "lowering requires unresolved Cond to be CFG-structured "
                    "before operation flattening"
                )
            _flatten(
                node.then_body if verdict else node.else_body,
                dict(environment),
                output,
                symbolic_loops,
                loop_carried,
            )
            continue
        if isinstance(node, Switch):
            value = _evaluate(node.expression, environment)
            if value is None:
                raise RuntimeError(
                    "lowering requires unresolved Switch to be CFG-structured"
                )
            _flatten(
                dict(node.cases).get(value, node.otherwise),
                dict(environment),
                output,
                symbolic_loops,
                loop_carried,
            )
            continue
        raise TypeError(f"unsupported LoopIR node {type(node).__name__}")


def _runtime_offset(expression, axis, environment):
    """Return ``expression - axis`` for one affine runtime-axis expression."""

    zero = dict(environment)
    one = dict(environment)
    zero[axis] = 0
    one[axis] = 1
    try:
        at_zero = expression.evaluate(zero)
        at_one = expression.evaluate(one)
    except KeyError as error:
        raise RuntimeError(
            f"runtime tile expression for {axis.name!r} has an unresolved symbol"
        ) from error
    if at_one - at_zero == 0:
        return 0
    if at_one - at_zero != 1:
        raise RuntimeError(
            f"runtime tile expression for {axis.name!r} is not axis+constant"
        )
    return int(at_zero)


def _project_tile(tile, environment):
    coord = []
    runtime = []
    for axis, expression in zip(tile.operand.axes, tile.indices):
        if axis.extent.free_params():
            runtime.append((
                axis,
                _runtime_offset(expression, axis, environment),
                _evaluate(expression, environment),
            ))
        else:
            value = _evaluate(expression, environment)
            if value is not None:
                coord.append((axis.name, value))
    # The first runtime axis sets the ring phase.  One the environment leaves unbound belongs
    # to a loop around this pipeline, which starts every ring over and so sets none.
    bound = tuple(entry for entry in runtime if entry[2] is not None)
    return tuple(coord), bound or tuple(runtime)


def _project_reference(tile, environment, covers=(), omit_axes=()):
    """Project one logical tile once for both sides of a Movement."""

    projection_environment = environment
    if covers:
        projection_environment = dict(environment)
        axes = [axis for expression in tile.indices for axis in expression.free_axes()]
        # Defaulting a runtime axis next to a bound one would bind the loop around this
        # pipeline, whose trip is not this reference's to name.
        in_pipeline = any(
            axis.extent.free_params() and environment.get(axis) is not None for axis in axes
        )
        for axis in axes:
            if not (in_pipeline and axis.extent.free_params()):
                projection_environment.setdefault(axis, 0)
    coordinate, runtime = _project_tile(tile, projection_environment)
    omitted = {name for name, _extent in omit_axes}
    if covers:
        operand_extents = {
            axis.name: axis.extent.constant_value
            for axis in tile.operand.axes
        }
        omitted.update(
            name for name, extent in covers
            if operand_extents.get(name) == int(extent)
        )
    if omitted:
        coordinate = tuple(
            item for item in coordinate if item[0] not in omitted
        )
    return coordinate, runtime


def _effect_source_regions(transfer, coordinate):
    """Coordinates this read SOURCES beyond the one it names, read off its Effect.

    The Effect's semantic tile carries each sourced coordinate as an expression of the agent, so
    a tile whose share straddles a storage boundary evaluates to a later value for the agents
    past it. Enumerating the agent is the whole derivation -- GIR asks the Effect, it does not
    rebuild the distribution.
    """
    effect = getattr(transfer, "effect", None)
    tile = getattr(effect, "tile", None)
    if tile is None:
        return ()
    named = dict(coordinate)
    found = []
    # The semantic tile prepends the agent to the operand's own indices, so align from the end.
    offset = max(0, len(tile.indices) - len(tile.operand.axes))
    local = dict(zip((a.name for a in transfer.local_tile.operand.axes),
                     transfer.local_tile.indices))
    for axis, expression in zip(tile.operand.axes, tile.indices[offset:]):
        own = named.get(axis.name)
        if own is None or expression.constant_value is not None:
            continue
        # Only the coordinate the Effect REWROTE is a sourced-elsewhere statement; every other
        # axis repeats the local tile's own index and says nothing.
        mine = local.get(axis.name)
        if mine is None or expr_equivalent(mine, expression):
            continue
        bound = list(expression.free_axes())
        extents = [free.extent.constant_value for free in bound]
        if not bound or any(extent is None for extent in extents):
            continue
        for point in itertools.product(*(range(int(e)) for e in extents)):
            sourced = _evaluate(expression, dict(zip(bound, point)))
            if sourced is not None and int(sourced) > int(own):
                found.append((axis.name, int(sourced)))
    return tuple(sorted(set(found)))


def _logical_coverage(tile, environment):
    bound = {
        id(key)
        for key in environment
        if hasattr(key, "extent")
    }
    result = []
    for operand_axis, expression in zip(tile.operand.axes, tile.indices):
        local = tuple(
            axis for axis in expression.free_axes()
            if id(axis) not in bound
            and axis is not operand_axis
            and axis.extent.constant_value is not None
        )
        if not local:
            continue
        extent = 1
        for axis in local:
            extent *= int(axis.extent.constant_value)
        result.append((operand_axis.name, extent))
    return tuple(result)


def _unbound_operand_axes(tile, environment):
    bound = {
        id(key)
        for key in environment
        if hasattr(key, "extent")
    }
    return tuple(
        (operand_axis.name, int(operand_axis.extent.constant_value))
        for operand_axis, expression in zip(tile.operand.axes, tile.indices)
        if id(operand_axis) not in bound
        and operand_axis.extent.constant_value is not None
        and expr_equivalent(expression, operand_axis)
        and int(operand_axis.extent.constant_value) > 1
    )


def _copy_omit_axes(tile, environment):
    result = {}
    for name, extent in (
        *_unbound_operand_axes(tile, environment),
        *_logical_coverage(tile, environment),
    ):
        result[name] = max(int(extent), result.get(name, 1))
    bound = {
        id(key)
        for key in environment
        if hasattr(key, "extent")
    }
    for operand_axis, expression in zip(tile.operand.axes, tile.indices):
        if (
            id(operand_axis) in bound
            and operand_axis.extent.constant_value is not None
            and int(operand_axis.extent.constant_value) > 1
            and operand_axis not in expression.free_axes()
        ):
            result[operand_axis.name] = max(
                int(operand_axis.extent.constant_value),
                result.get(operand_axis.name, 1),
            )
    return tuple(result.items())


def _read_issue_axes(program, profile):
    """Finalized prefetch-pass axes used only for target register projection."""

    axes_by_name = {axis.name: axis for axis in program.axes}
    by_identity = {}
    by_operand = {}
    for operation in operations(program):
        if not isinstance(operation, Movement) \
                    or operation.op is not DS_LOAD:
            continue
        axes = tuple(
            axes_by_name[name]
            for name in (
                profile.read_issue_axes(operation)
                if profile is not None else ()
            )
            if name in axes_by_name
        )
        by_identity[operation._identity] = axes
        for transfer in operation.transfers:
            present = {
                id(axis): axis
                for axis in by_operand.get(transfer.local_tile.operand.name, ())
            }
            present.update({id(axis): axis for axis in axes})
            by_operand[transfer.local_tile.operand.name] = tuple(present.values())
    return by_identity, by_operand


def _ref(
    tile,
    level,
    environment,
    gens,
    *,
    destination=False,
    shared_delta=0,
    absolute=None,
    profile=None,
    size_bytes_override=None,
    size_regs_override=None,
    covers=(),
    prefetch_steps=0,
    issue_axes=(),
    omit_axes=(),
    projection=None,
    coord_override=None,
):
    space = level.name.lower()
    size_bytes = int(size_bytes_override or 0)
    size_regs = int(size_regs_override or 0)
    coordinate, runtime = (
        _project_reference(tile, environment, covers, omit_axes)
        if projection is None else projection
    )
    if coord_override:
        name, value = coord_override
        coordinate = tuple((axis, value if axis == name else held)
                           for axis, held in coordinate)
    gir_tile = Tile(
        tile.operand.name,
        space,
        coordinate,
        tuple(
            item for item in (
                ("regs", size_regs) if size_regs else None,
                ("bytes", size_bytes) if size_bytes else None,
            )
            if item is not None
        ),
    )
    if space == "shared":
        region = (
            profile.region_index(tile.operand.name, coordinate)
            if profile is not None else 0
        )
        key = (tile.operand.name, region)
        gen = gens.setdefault(key, Gen(len(gens), 1))
        # The innermost runtime axis sets the LDS ring phase (outer persistent
        # axes reset rings across tiles rather than rotating within a tile).
        runtime_offset = runtime[-1][1] if runtime else 0
        if absolute:
            runtime_value = next(
                (value for _axis, _offset, value in reversed(runtime) if value is not None),
                0,
            )
            return Ref(
                gir_tile,
                phase=AbsolutePhase(
                    int(runtime_value) % max(1, gen.ring)
                ),
                covers=covers,
                size_bytes=size_bytes,
            )
        return Ref(
            gir_tile,
            phase=RelativePhase(
                gen,
                int(shared_delta) + int(runtime_offset),
            ),
            covers=covers,
            size_bytes=size_bytes,
        )
    if space == "register":
        logical_coordinate = dict(coordinate)
        logical_coordinate.update({
            key.name: value
            for key, value in environment.items()
            if hasattr(key, "extent")
            and not key.extent.free_params()
            and key.name not in logical_coordinate
            and value is not None
        })
        logical_coordinate.update({
            axis.name: value
            for axis, _offset, value in runtime
            if value is not None
        })
        copy_phase = next(
            (
                int(value)
                for axis, value in environment.items()
                if hasattr(axis, "extent")
                and axis.extent.free_params()
                and value is not None
            ),
            0,
        )
        placement_environment = (
            {
                getattr(key, "name", key): value
                for key, value in environment.items()
                if value is not None
            }
            if prefetch_steps else logical_coordinate
        )
        group, slot, ring = (
            profile.register_location(
                tile.operand.name,
                logical_coordinate,
                prefetch_steps=prefetch_steps,
                copy_phase=copy_phase,
                placement_environment=placement_environment,
                issue_axes=issue_axes,
            )
            if profile is not None else (0, 0, 1)
        )
        unit_index = (
            profile.unit_index(tile.operand.name, coordinate)
            if profile is not None else 0
        )
        reference = Ref(
            gir_tile,
            group=group,
            slot=slot,
            reg_ring=ring,
            unit_index=unit_index,
            unit_indexes=(),
            issue_axes=issue_axes,
            covers=covers,
            size_regs=size_regs,
        )
        if destination:
            indexes = tuple(dict.fromkeys(
                profile.unit_index(tile.operand.name, dict(coordinate))
                if profile is not None else unit_index
                for coordinate in covered_coords(reference)
            ))
            reference = replace(reference, unit_indexes=indexes)
        return reference
    return Ref(gir_tile, covers=covers, size_bytes=size_bytes)


def _dependency_map(program, profile=None):
    if profile is not None:
        return _build_dependency_ledger(program, profile)

    result = {}
    derived = dependences(program)
    required = required_dependences(program, derived)
    distributed = (
        profile.as_meta().get("agent_distributed", {})
        if profile is not None else {}
    )
    operations_by_identity = {}
    for operation in operations(program):
        operations_by_identity[operation._identity] = operation
    movement_units = {}
    for operation in operations_by_identity.values():
        if not isinstance(operation, Movement) \
                or operation.op is not TENSOR_LOAD:
            continue
        unit = tuple(dict.fromkeys(
            transfer.local_tile.operand.name
            for transfer in operation.transfers
        ))
        for name in unit:
            movement_units.setdefault(name, unit)
    seen = set()
    for dependence in derived:
        if not dependence.crossing_raw:
            continue
        completion = dependence.complete.operation.completion
        counter = (
            completion.name
            if completion is not IMMEDIATE else "immediate"
        )
        present = tuple(dict.fromkeys(
            transfer.local_tile.operand.name
            for transfer in dependence.complete.operation.transfers
        ))
        crossing_unit = next(
            (
                movement_units[name]
                for name in present
                if name in movement_units
            ),
            present,
        )
        complete_id = dependence.complete.operation._identity
        crossing_key = complete_id, crossing_unit, counter
        if crossing_key in seen:
            continue
        seen.add(crossing_key)
        result.setdefault(complete_id, []).append((
            None,
            (
                _DependencyEndpoint(crossing_unit, "shared", "tensor_load"),
                counter,
                "crossing-RAW",
                "wave",
            ),
        ))

    for dependence in required:
        kind = dependence.kind.name
        operand = dependence.complete.tile.operand.name
        completion = dependence.complete.operation.completion
        counter = (
            completion.name
            if completion is not IMMEDIATE
            else "immediate"
        )
        if kind == "RAW":
            legacy_kind = "RAW-residency"
        elif (
            isinstance(dependence.issue.operation, Movement)
            and dependence.issue.operation.op is DS_LOAD
            and dependence.issue.level.name == "REGISTER"
        ):
            legacy_kind = (
                "inplace-WAR"
                if profile is not None
                and profile.register_refill_in_place(operand)
                else "rotation-WAR"
            )
            issue_completion = dependence.issue.operation.completion
            counter = (
                issue_completion.name
                if issue_completion is not IMMEDIATE
                else "immediate"
            )
        else:
            legacy_kind = (
                "inplace-WAR"
                if profile is not None
                and profile.shared_refill_in_place(operand)
                else "rotation-WAR"
            )
        scope = (
            "wave"
            if legacy_kind == "rotation-WAR"
            else "block"
            if distributed.get(dependence.complete.tile.operand.name, False)
            else "wave"
        )
        key = (
            dependence.issue.occurrence.path,
            dependence.complete.tile.operand.name,
            completion,
            counter,
            legacy_kind,
            scope,
        )
        if key in seen:
            continue
        seen.add(key)
        unit = (
            tuple(dict.fromkeys(
                transfer.local_tile.operand.name
                for transfer in dependence.complete.operation.transfers
            ))
            if isinstance(dependence.complete.operation, Movement)
            and dependence.complete.operation.op is TENSOR_LOAD
            else operand
        )
        if kind == "RAW":
            endpoint = (
                _DependencyEndpoint(unit, "global", gen=("iter",))
                if isinstance(dependence.complete.operation, Movement)
                and dependence.complete.operation.op is TENSOR_LOAD
                else _DependencyEndpoint(operand, "shared")
            )
        elif (
            isinstance(dependence.issue.operation, Movement)
            and dependence.issue.operation.op is DS_LOAD
        ):
            endpoint = _DependencyEndpoint(operand, "g0", "lastread")
        else:
            endpoint = _DependencyEndpoint(operand, "shared", "lastread")
        entry = (
            endpoint,
            counter,
            legacy_kind,
            scope,
        )
        issue_id = dependence.issue.operation._identity
        generation = None
        if (
            kind == "RAW"
            and isinstance(dependence.complete.operation, Movement)
            and dependence.complete.operation.op is TENSOR_LOAD
            and isinstance(dependence.issue.operation, Movement)
            and dependence.issue.operation.op is DS_LOAD
        ):
            runtime_axes = tuple(
                axis
                for axis in dependence.issue.tile.operand.axes
                if axis.extent.free_params()
            )
            expressions = dependence_logical_tile(dependence)
            base_point = {
                axis: 0
                for expression in expressions
                for axis in expression.free_axes()
            }
            base_point.update({axis: 0 for axis in runtime_axes})
            expressions = tuple(
                expression.substitute(base_point)
                for expression in expressions
            )
            generation = expressions
        result.setdefault(issue_id, []).append((generation, entry))
    return {
        identity: tuple(dict.fromkeys(records))
        for identity, records in result.items()
    }


class ProjectedDependence(NamedTuple):
    """One projected dependence the GIR instruction carries.

    ``endpoint`` is a ledger endpoint, ``counter`` names the completion,
    ``kind`` is the hazard (``inplace-WAR``, ``rotation-WAR``, ``crossing-RAW``),
    and ``scope`` is ``wave`` or ``block``.
    """

    endpoint: object
    counter: object
    kind: str
    scope: str


def _completion_counter(completion):
    return (
        completion.name
        if completion is not IMMEDIATE else "immediate"
    )


def _build_dependency_ledger(program, profile):
    """Build the finalized dependency ledger from scheduled operation roles."""

    ordered = operations(program)
    distributed = profile.as_meta().get("agent_distributed", {})
    reads = {}
    copies = []
    computes = []
    for operation in ordered:
        if isinstance(operation, Movement):
            if operation.op is TENSOR_LOAD:
                copies.append(operation)
            elif operation.op is DS_LOAD:
                for transfer in operation.transfers:
                    reads.setdefault(
                        transfer.local_tile.operand.name,
                        [],
                    ).append(operation)
        elif isinstance(operation, Compute):
            computes.append(operation)

    result = {}

    def add(operation, generation, endpoint, counter, kind, scope):
        record = generation, ProjectedDependence(endpoint, counter, kind, scope)
        records = result.setdefault(operation._identity, [])
        if record not in records:
            records.append(record)

    copy_groups = {}
    for operation in copies:
        unit = tuple(dict.fromkeys(
            transfer.local_tile.operand.name
            for transfer in operation.transfers
        ))
        completion = operation.completion
        copy_groups.setdefault((completion, unit), operation)

        for name in unit:
            operand_reads = reads.get(name, ())
            if not operand_reads:
                continue
            read = operand_reads[0]
            kind = (
                "inplace-WAR"
                if profile.shared_refill_in_place(name)
                else "rotation-WAR"
            )
            scope = (
                "wave"
                if kind == "rotation-WAR"
                else "block" if distributed.get(name, False)
                else "wave"
            )
            add(
                operation,
                None,
                _DependencyEndpoint(name, "shared", "lastread"),
                _completion_counter(read.completion),
                kind,
                scope,
            )

        if any(name in profile.copy_first for name in unit):
            add(
                operation,
                None,
                _DependencyEndpoint(unit, "shared", "tensor_load"),
                _completion_counter(completion),
                "crossing-RAW",
                "wave",
            )

    for (completion, unit), _copy in copy_groups.items():
        waiter_name = next(
            (name for name in unit if name in reads),
            None,
        )
        if waiter_name is None:
            continue
        waiter = reads[waiter_name][0]
        add(
            waiter,
            None,
            _DependencyEndpoint(unit, "global", gen=("iter",)),
            _completion_counter(completion),
            "RAW-residency",
            "block" if distributed.get(waiter_name, False) else "wave",
        )

    consumed = {
        tile.operand.name
        for compute in computes
        for tile in compute.reads
    }
    for name, operand_reads in reads.items():
        if name not in consumed:
            continue
        for operation in operand_reads:
            kind = (
                "inplace-WAR"
                if profile.register_refill_in_place(name)
                else "rotation-WAR"
            )
            scope = (
                "wave"
                if kind == "rotation-WAR"
                else "block" if distributed.get(name, False)
                else "wave"
            )
            add(
                operation,
                None,
                _DependencyEndpoint(name, "g0", "lastread"),
                _completion_counter(operation.completion),
                kind,
                scope,
            )

    for compute in computes:
        for tile in compute.reads:
            name = tile.operand.name
            operand_reads = reads.get(name, ())
            if not operand_reads:
                continue
            read = operand_reads[0]
            add(
                compute,
                None,
                _DependencyEndpoint(name, "shared"),
                _completion_counter(read.completion),
                "RAW-residency",
                "block" if distributed.get(name, False) else "wave",
            )

    return {
        identity: tuple(records)
        for identity, records in result.items()
    }


def _operation_dependencies(dependencies, operation, environment):
    projected = []
    actual_generation = None
    for generation, entry in dependencies.get(operation._identity, ()):
        if generation is not None and actual_generation is None:
            tiles = (
                tuple(transfer.local_tile for transfer in operation.transfers)
                if isinstance(operation, Movement)
                else tuple(
                    tile
                    for tile in operation.reads + operation.writes
                )
            )
            tile = next(
                (
                    candidate
                    for candidate in tiles
                    if any(
                        axis.extent.free_params()
                        for axis in candidate.operand.axes
                    )
                ),
                tiles[0] if tiles else None,
            )
            if tile is not None:
                projection_environment = dict(environment)
                runtime_axes = tuple(
                    axis
                    for axis in tile.operand.axes
                    if axis.extent.free_params()
                )
                projection_environment.update({
                    axis: 0 for axis in runtime_axes
                })
                for expression in tile.indices:
                    for axis in expression.free_axes():
                        if (
                            axis not in projection_environment
                            and axis.name not in projection_environment
                        ):
                            projection_environment[axis] = 0
                actual_generation = tuple(
                    expression.substitute(projection_environment)
                    for expression in tile.indices
                )
        if generation is not None and (
            actual_generation is None
            or len(generation) != len(actual_generation)
            or not all(
                expr_equivalent(expected, actual)
                for expected, actual in zip(generation, actual_generation)
            )
        ):
            continue
        if entry not in projected:
            projected.append(entry)
    return tuple(projected)


def _project_explicit_transfers(operation, environment):
    """Collapse only coverage proven by explicit local tiles on one issue."""

    groups = {}
    for index, transfer in enumerate(operation.transfers):
        groups.setdefault(transfer.local_tile.operand, []).append((index, transfer))
    projected = []
    coverage = {}
    for operand, members in groups.items():
        if len(members) == 1:
            index, transfer = members[0]
            projected.append((index, transfer))
            coverage[index] = _logical_coverage(transfer.local_tile, environment)
            continue
        coordinates = []
        for _index, transfer in members:
            probe = dict(environment)
            for expression in transfer.local_tile.indices:
                probe.update({
                    axis: 0 for axis in expression.free_axes()
                    if axis not in probe
                })
            values = tuple(
                _evaluate(expression, probe)
                for expression in transfer.local_tile.indices
            )
            if any(value is None for value in values):
                coordinates = []
                break
            coordinates.append(values)
        varying = []
        if coordinates:
            for axis_index, axis in enumerate(operand.axes):
                values = sorted({
                    coordinate[axis_index] for coordinate in coordinates
                })
                if len(values) <= 1:
                    continue
                if values != list(range(values[0], values[0] + len(values))):
                    varying = []
                    break
                varying.append((axis.name, len(values)))
        volume = 1
        for _axis, extent in varying:
            volume *= extent
        if varying and volume == len(members):
            representative = min(
                range(len(members)),
                key=lambda member: coordinates[member],
            )
            index, transfer = members[representative]
            projected.append((index, transfer))
            coverage[index] = tuple(varying)
        else:
            for index, transfer in members:
                projected.append((index, transfer))
                coverage[index] = _logical_coverage(
                    transfer.local_tile,
                    environment,
                )
    projected.sort(key=lambda item: item[0])
    return tuple(projected), coverage


def _convert_compute(
    operation,
    environment,
    gens,
    deps,
    profile,
    source_issue_axes,
):
    coord = {}
    for tile in operation.reads + operation.writes:
        for axis, expression in zip(tile.operand.axes, tile.indices):
            if axis.extent.free_params():
                continue
            value = _evaluate(expression, environment)
            if value is not None:
                coord.setdefault(axis.name, value)
    if profile is not None:
        order = tuple(profile.as_meta().get("inner_axis_order", ()))
        coord = {
            name: coord[name]
            for name in order
            if name in coord
        } | {
            name: value
            for name, value in coord.items()
            if name not in order
        }
    srcs = tuple(
        _ref(
            tile,
            REGISTER,
            environment,
            gens,
            profile=profile,
            size_bytes_override=0,
            size_regs_override=(
                profile.fragment_regs(tile.operand.name)
                if profile is not None else 0
            ),
            issue_axes=tuple(
                axis.name
                for axis in (source_issue_axes or {}).get(
                    tile.operand.name,
                    (),
                )
            ),
        )
        for tile in operation.reads
    )
    dsts = tuple(
        (
            Ref(Tile("acc", "register", tuple(coord.items())))
            if tile.operand.role.name == "OUTPUT"
            else _ref(
                tile,
                REGISTER,
                environment,
                gens,
                destination=True,
                profile=profile,
                size_bytes_override=0,
                size_regs_override=(
                    profile.fragment_regs(tile.operand.name)
                    if profile is not None else 0
                ),
            )
        )
        for tile in operation.writes
    )
    return Mma(
        srcs,
        dsts,
        coord=tuple(coord.items()),
        block=(
            "*".join(
                f"{name}(k)"
                for name in (
                    profile.as_meta().get("mma_inputs", ())
                    if profile is not None else ()
                )
            )
        ),
        deps=_operation_dependencies(deps, operation, environment),
    )


def _convert(
    operation,
    environment,
    gens,
    deps,
    *,
    source_delta=0,
    destination_delta=0,
    absolute=None,
    profile=None,
    carried=False,
    before_loop=False,
    issue_axes=(),
    source_issue_axes=None,
):
    """Project one LoopIR operation.

    ``carried`` is set for a body the pattern lowered as part of a counted
    loop (its steady body, or a drain peel of that loop) and for anything
    nested in a symbolic ``Loop``. Those reads take the profile's prefetch
    lead. ``before_loop`` is the pipeline prologue: it runs before any trip,
    so it keeps only the dependences that do not wait on a previous trip.
    Neither decision reads the GIR block role.
    """
    if isinstance(operation, Movement):
        tensor_load = operation.op is TENSOR_LOAD
        local_read = operation.op is DS_LOAD
        indexed_transfers, explicit_coverage = _project_explicit_transfers(
            operation,
            environment,
        )
        prefetch_steps = (
            profile.read_prefetch_steps(operation)
            if local_read and carried and profile is not None
            else 0
        )
        issue_axis_names = tuple(axis.name for axis in issue_axes)
        projected_transfers = []
        for index, transfer in indexed_transfers:
            covers = (
                explicit_coverage.get(index, ())
                if local_read
                else _logical_coverage(transfer.local_tile, environment)
                if not tensor_load else ()
            )
            omit_axes = (
                tuple(dict.fromkeys((
                    *explicit_coverage.get(index, ()),
                    *_copy_omit_axes(transfer.local_tile, environment),
                )))
                if tensor_load else ()
            )
            size_bytes = (
                profile.bulk_bytes(transfer.local_tile.operand.name)
                if tensor_load and profile is not None else 0
            )
            size_regs = (
                profile.fragment_regs(transfer.local_tile.operand.name)
                if not tensor_load and profile is not None else 0
            )
            projected_transfers.append((
                transfer,
                covers,
                size_bytes,
                size_regs,
                _project_reference(
                    transfer.local_tile,
                    environment,
                    covers,
                    omit_axes,
                ),
            ))
        srcs = tuple(
            _ref(
                transfer.local_tile,
                transfer.source,
                environment,
                gens,
                shared_delta=source_delta,
                absolute=absolute,
                profile=profile,
                size_bytes_override=size_bytes,
                size_regs_override=size_regs,
                covers=covers,
                prefetch_steps=prefetch_steps,
                issue_axes=issue_axis_names,
                projection=projection,
            )
            for transfer, covers, size_bytes, size_regs, projection
            in projected_transfers
        )
        dsts = tuple(
            _ref(
                transfer.local_tile,
                transfer.destination,
                environment,
                gens,
                destination=True,
                shared_delta=destination_delta,
                absolute=absolute,
                profile=profile,
                size_bytes_override=size_bytes,
                size_regs_override=size_regs,
                covers=covers,
                prefetch_steps=prefetch_steps,
                issue_axes=issue_axis_names,
                projection=projection,
            )
            for transfer, covers, size_bytes, size_regs, projection
            in projected_transfers
        )
        if local_read:
            # The agents past a storage boundary source this read from the NEXT region. Naming
            # that buffer here is what gives the frame contract its producer edge, so the wait
            # lands on this read and not on the first one whose coordinate names the region.
            srcs = srcs + tuple(
                _ref(transfer.local_tile, transfer.source, environment, gens,
                     shared_delta=source_delta, absolute=absolute, profile=profile,
                     size_bytes_override=size_bytes, size_regs_override=size_regs,
                     covers=covers, prefetch_steps=prefetch_steps,
                     issue_axes=issue_axis_names, projection=projection,
                     coord_override=sourced)
                for transfer, covers, size_bytes, size_regs, projection
                in projected_transfers
                for sourced in _effect_source_regions(transfer, projection[0])
            )
        operation_deps = _operation_dependencies(
            deps,
            operation,
            environment,
        )
        if before_loop and operation.op is TENSOR_LOAD:
            operation_deps = tuple(
                item for item in operation_deps
                if item[2] == "crossing-RAW"
            )
        elif before_loop:
            operation_deps = tuple(
                item for item in operation_deps
                if item[2] == "RAW-residency"
            )
        advance = (
            profile.read_advance(operation)
            if local_read and prefetch_steps and profile is not None
            else 0
        )
        return Move(
            srcs,
            dsts,
            op=operation.op.__name__.lower(),
            deps=operation_deps,
            unit=tuple(dict.fromkeys(
                transfer.local_tile.operand.name
                for transfer in operation.transfers
            )) if tensor_load else (),
            advance=advance,
            issue=(
                profile.read_issue(operation, environment)
                if profile is not None and carried
                else tuple(
                    (axis.name, int(environment.get(axis, 0)))
                    for axis in issue_axes
                )
            ) if local_read else (),
        )
    return _convert_compute(
        operation,
        environment,
        gens,
        deps,
        profile,
        source_issue_axes,
    )


def _parameter_minus_constant(expression):
    if expression.op == "param":
        return expression.args[0].name, 0
    if expression.op != "add":
        return "", 0
    variable = ""
    constant = 0
    for argument in expression.args:
        if argument.op == "param":
            variable = argument.args[0].name
        elif argument.op == "const":
            constant += argument.args[0]
        else:
            return "", 0
    return variable, -constant


def _explicit_pipeline_depth(program):
    depth = 0
    for occurrence in occurrences(program):
        operation = occurrence.node
        if not isinstance(operation, Movement) \
                or operation.op is not TENSOR_LOAD:
            continue
        for transfer in operation.transfers:
            for axis, expression in zip(
                transfer.local_tile.operand.axes,
                transfer.local_tile.indices,
            ):
                if not axis.extent.free_params():
                    continue
                try:
                    depth = max(
                        depth,
                        _runtime_offset(expression, axis, {}),
                    )
                except RuntimeError:
                    continue
    return depth


def _convert_body(
    body,
    gens,
    deps,
    environment=None,
    *,
    source_delta=0,
    destination_delta=0,
    absolute=None,
    profile=None,
    carried=False,
    before_loop=False,
    issue_axes=None,
    source_issue_axes=None,
):
    flattened = []
    symbolic = []
    _flatten(body, dict(environment or {}), flattened, symbolic)
    converted = []
    for item in flattened:
        converted.append(
            _convert(
                item.operation,
                dict(item.environment),
                gens,
                deps,
                source_delta=source_delta,
                destination_delta=destination_delta,
                absolute=absolute,
                profile=profile,
                carried=carried or item.loop_carried,
                before_loop=before_loop and not item.loop_carried,
                issue_axes=(issue_axes or {}).get(
                    item.operation._identity,
                    (),
                ),
                source_issue_axes=source_issue_axes,
            )
        )
    return converted, symbolic


# ---------------------------------------------------------------------------
# CFG construction and LoopIR -> GIR edge projection
#
# The only place that knows how a LoopIR ``Let``/``Loop`` body turns into the
# phase a GIR edge carries.  A pattern records, per block it emits, the
# BlockBinding that body was lowered under; ``CfgBuilder.finish`` projects
# every CFG edge of the finished program into an ``EdgeSemantics`` phase bind.
# Nothing here is stored on the GIR: it keeps the projected per-edge state
# only, and ``gir.cfg_edit`` maintains it when scaffold passes edit the CFG.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockBinding:
    """The LoopIR binding a block body was lowered under.

    Every field is read off the authored ``Let``/``Loop`` that produced the
    block:

    ``axis`` / ``value``
        the axis a ``Let`` (a steady copy, a drain peel) bound for
        this body, and its evaluated value.  ``None`` when no axis is bound.
    ``absolute``
        the body is a peeled/prologue/short body: its phases are fixed points,
        not loop-carried.  ``handoff`` is the generation it hands to its
        successors.
    ``loop_axis`` / ``span``
        set only on the last body of a counted ``Loop``: that loop's axis, and
        how many consecutive bodies one trip covers.  Leaving this body (back
        to the header or out of the loop) advances the axis by ``span``.
    ``gen_binds``
        optional per-``Gen`` phase binds.  A gen listed here keeps its own
        bind; every other gen takes the shared bind.
    """

    axis: object = None
    value: int = 0
    absolute: bool = False
    handoff: int = 0
    loop_axis: object = None
    span: int = 0
    gen_binds: Mapping = field(default_factory=dict)


def allocate_gens(program, profile) -> dict:
    """Allocate one Gen per (operand, region) with a shared ring from profile.

    Pattern-independent; A and B may differ in ``ring`` (decoupled PGR / LDSBuffer).
    """
    gens = {}
    next_id = 0
    operands = getattr(program, "operands", ()) or ()
    metadata = (
        profile.as_meta()
        if profile is not None and hasattr(profile, "as_meta")
        else {}
    )
    region_counts = metadata.get("operand_regions", {}) or {}
    for op in operands:
        name = getattr(op, "name", op)
        if getattr(op, "is_output", False):
            continue
        ring = 0
        if profile is not None and hasattr(profile, "shared_ring"):
            try:
                ring = int(profile.shared_ring(name) or 0)
            except Exception:
                ring = 0
        elif profile is not None and hasattr(profile, "depths"):
            shared = getattr(profile.quantities.depths, "shared", None)
            if callable(shared):
                try:
                    val = shared(name)
                    if val is not None:
                        ring = int(val)
                except Exception:
                    pass
        if ring <= 0:
            continue
        regions = max(1, int(region_counts.get(name, 1)))
        for region in range(regions):
            gens[(name, region)] = Gen(id=next_id, ring=ring)
            next_id += 1
    return gens


def _same_axis(left, right) -> bool:
    if left is None or right is None:
        return False
    return left is right or getattr(left, "name", left) == getattr(
        right, "name", right
    )


def _clone_bind(bind):
    if isinstance(bind, Absolute):
        return Absolute(bind.expr)
    if isinstance(bind, Relative):
        return Relative(bind.axis, int(bind.delta))
    return bind


def _shared_bind(
    source: Optional[BlockBinding],
    target: Optional[BlockBinding],
):
    """The phase one shared LoopIR axis projects, or ``None`` to transfer nothing.

    The phase is decided by the *source* body's structure, never by which
    edge it is:

    * an absolute (peeled) source hands its ``handoff`` generation over:
      ``Absolute(handoff)``;
    * the last body of a counted loop advances the loop axis by its ``span``
      whether the edge goes back to the header or out of the loop:
      ``Relative(loop_axis, span)``;
    * a body followed by another body bound on the *same* axis advances by the
      difference of the two bound values: ``Relative(axis, Δvalue)``.

    A body with a span that is followed by the next body on its own axis is still continuing the
    chain, so the step wins there; the span is what LEAVING the chain owes.
    """

    if source is None:
        return None
    if source.absolute:
        return Absolute(int(source.handoff))
    # Continuing the chain is a step between two bound values; LEAVING it -- the latch, or an
    # exit -- owes the loop axis the span.  Which of the two an edge is, is the only thing the
    # target can say that the source cannot, so it is the one question asked of it.
    continues = (
        target is not None
        and _same_axis(source.axis, target.axis)
        and int(target.value) > int(source.value)
    )
    if source.span and not continues:
        return Relative(source.loop_axis, int(source.span))
    if target is not None and _same_axis(source.axis, target.axis):
        return Relative(source.axis, int(target.value) - int(source.value))
    return None


def project_edge(
    source: Optional[BlockBinding],
    target: Optional[BlockBinding],
    gens: Mapping,
) -> EdgeSemantics:
    """Pure projection of one CFG edge from its endpoint LoopIR bindings.

    Each gen is projected on its own.  ``source.gen_binds`` supplies a gen
    whose advance is not the shared axis (decoupled PGRA/B); every other gen
    takes :func:`_shared_bind`.  A program whose LoopIR really has one axis
    for every operand therefore still gets one bind value, recorded per gen.
    ``pred``, ``latch`` and ``exit`` are left for ``rederive_edge_state``.
    """

    shared = _shared_bind(source, target)
    overrides = source.gen_binds if source is not None else {}
    phase_bind = {}
    for gen in gens.values():
        bind = overrides.get(gen)
        if bind is None:
            bind = _clone_bind(shared)
        if bind is not None:
            phase_bind[gen] = bind
    axes = []
    for bind in phase_bind.values():
        if isinstance(bind, Relative) and not any(
            _same_axis(bind.axis, axis) for axis in axes
        ):
            axes.append(bind.axis)
    return EdgeSemantics(
        carried_axes=tuple(axes),
        phase_bind=phase_bind,
    )


def project_edges(prog, bindings: Mapping[str, BlockBinding]) -> dict:
    """``{(src, dst): EdgeSemantics}`` for every CFG edge of ``prog``.

    ``bindings`` maps each block label to the binding its body was lowered
    under; a block without one (and the implicit ``end`` sink) binds nothing.
    """
    gens = getattr(prog, "gens", None) or {}
    semantics = {}
    for label, block in prog.blocks.items():
        for target in terminator_targets(block.term):
            key = (label, target)
            if key in semantics:
                raise RuntimeError(f"duplicate CFG edge {label}->{target}")
            semantics[key] = project_edge(
                bindings.get(label), bindings.get(target), gens
            )
    return semantics


def bind_block(prog, label, binding: BlockBinding):
    """Project ``binding`` onto the edges leaving a block added to a lowered ``prog``.

    For a pattern that wraps another pattern's program: the block it adds has a LoopIR binding
    of its own.  The enclosing ``CfgEdit`` session derives the rest of the edge state.
    """
    for target in terminator_targets(prog.blocks[label].term):
        prog.edge_semantics[(label, target)] = project_edge(binding, None, prog.gens)


def attach_edge_state(prog, bindings: Mapping[str, BlockBinding]):
    """Install the projected binds on a freshly lowered ``prog`` and derive
    the rest of its edge state; the lowering-side entry into ``gir.edge_state``."""
    prog.edge_semantics = project_edges(prog, bindings)
    rederive_edge_state(prog)
    return prog


class CfgBuilder:
    """Build blocks from LoopIR bodies; never state edge semantics.

    A pattern states, per block, the LoopIR binding its body was lowered under
    (a ``BlockBinding``, kept here on the lowering side) and a terminator built
    from the authored ``Cond`` / ``Loop``.  :meth:`finish` hands the bindings
    to :func:`attach_edge_state`, which projects every edge's phase bind from
    its two endpoint bindings and derives the rest from the CFG.  The GIR
    never sees a binding.
    """

    def __init__(self, gens):
        self.program = Program()
        self.program.gens = dict(gens)
        self.gens = gens
        self._bindings = {}

    def add(self, block, binding=None):
        if block.block_role is None:
            block.block_role = BlockRole()
        self.program.add_block(block)
        self._bindings[block.phase] = binding or BlockBinding()
        return block

    def finish(self):
        # Body projection may discover profile-less or dynamically indexed
        # regions through Ref construction.
        self.program.gens = dict(self.gens)
        return attach_edge_state(self.program, self._bindings)


def lower_to_gir(
    program: LoopProgram,
    profile=None,
    *,
    include_dependencies=True,
    verify=True,
) -> Program:
    """Convert finalized LoopIR to GIR via :class:`CfgPattern` dispatch."""

    if not isinstance(program, LoopProgram):
        raise TypeError("lower_to_gir expects a LoopIR Program")
    if not isinstance(include_dependencies, bool):
        raise TypeError("include_dependencies must be a bool")
    if not isinstance(verify, bool):
        raise TypeError("lower_to_gir.verify must be a bool")
    if verify:
        program.check()
        if profile is not None:
            profile.validate(program)
    from .cfg_patterns import CfgPattern

    pattern = CfgPattern.match_root(program, profile)
    return pattern.emit(
        program,
        profile,
        include_dependencies=include_dependencies,
    )


def gir_text(program) -> str:
    """Render an already-built GIR Program for diagnostics."""
    if program is None:
        return "# GIR unavailable: this kernel has no GIR program\n"
    try:
        return (
            "# GIR dump (observability; finalized layer-2 program)\n"
            f"# counts = {gir_counts(program)}\n"
            + render_gir(program)
            + "\n"
        )
    except Exception as error:
        return f"# GIR render failed: {error}\n"


__all__ = ["gir_text", "lower_to_gir"]
