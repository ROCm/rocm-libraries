# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LoopSkeleton and shape-owned construction from phase-free theta operations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from functools import lru_cache
import heapq
import itertools
from math import gcd

from . import geometry
from .loopir import (
    DS_LOAD,
    DRAIN,
    PROLOGUE,
    SHORT,
    STEADY,
    TENSOR_LOAD,
    Axis,
    Compare,
    Compute,
    Cond,
    Expr,
    Let,
    Loop,
    Movement,
    Program,
    Region,
    Switch,
    expr_equivalent,
    find_loop,
    operations,
    replace,
    rewrite_operation,
    substitute_operation,
    unroll,
    walk,
)
from .loopir.functional import (
    _defer_loops,
    _hoist_region,
    _rewrite_region,
    _schedule_runs,
    _unroll_region,
    _unroll_runs,
)
from .decoder import (
    DecodedSchedule,
    ThetaEmitter,
    ThetaOperationBundle,
    ThetaProfileFactory,
)
from .quantities import ring_positions


class RefillOrder:
    """Stable occurrence schedule satisfying physical-register RAW/WAR edges."""

    def __init__(self, bundle):
        self.bundle = bundle
        self._occurrence_cache = {}

    @property
    def theta(self):
        return self.bundle.theta

    @property
    def axes(self):
        return self.bundle.axes

    @property
    def params(self):
        return self.bundle.params

    @property
    def quantities(self):
        return self.bundle.quantities

    @property
    def operation_descriptors(self):
        return self.bundle.operation_descriptors

    @property
    def operation_groups(self):
        return self.bundle.operation_groups

    def tile_coordinate(self, tile):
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

    def register_occurrence(
        self,
        tile,
        *,
        placement_environment=None,
        prefetch_steps=0,
        groups=None,
    ):
        descriptor = self.theta.op(tile.operand.name)
        coordinate = self.tile_coordinate(tile)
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
        cached = self._occurrence_cache.get(cache_key)
        if cached is not None:
            return cached
        labels = tuple(descriptor.fragment.groups()) or ("g0",)
        group_number = geometry.group_index(
            self.theta, descriptor, coordinate
        )
        group_number = min(max(0, int(group_number)), len(labels) - 1)
        group = labels[group_number]
        buffers = self.quantities.register_buffers(descriptor, group)
        if prefetch_steps:
            slots, _source = self.quantities.read_placement(
                descriptor,
                prefetch_steps,
                groups=groups or (group,),
            )
            expression = slots[0][1]
            for axis in expression.free_axes():
                value = bindings.get(axis, bindings.get(axis.name, 0))
                bindings[axis] = value
                bindings[axis.name] = value
            slot = expression.evaluate(bindings)
        else:
            slot = geometry.ring_slot(
                self.theta, descriptor, group, buffers
            ).evaluate(coordinate)
        unit = geometry.unit_tile_index(
            self.theta, descriptor, coordinate
        )

        varying = geometry.varying_axes(self.theta, descriptor)
        strides, span = geometry.axis_strides(
            self.theta,
            varying,
            geometry.transfer_extents(self.theta, descriptor),
        )
        position = sum(
            int(strides[name]) * int(coordinate.get(name, 0))
            for name in strides
        )
        outer = self.theta.summation_chunk_name("iter")
        ordinal = (
            int(coordinate.get(outer, 0)) * max(1, int(span)) + position
        )
        value = (
            int(coordinate.get(outer, 0)),
            tuple(
                (name, int(coordinate.get(name, 0)))
                for name in varying
            ),
        )
        occurrence = (
            descriptor.name,
            group,
            int(slot),
            int(unit),
        ), value, ordinal
        self._occurrence_cache[cache_key] = occurrence
        return occurrence

    def schedule(self, run):
        """Return a value-safe order, or ``None`` when the run is unchanged."""

        units = tuple(run)
        if not self.bundle.needs_refill_schedule:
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
                    key, value, ordinal = self.register_occurrence(tile)
                    users[key][value].append(index)
                    requirements[index].append((key, value))
                    ordinals[key][value] = ordinal
                    resident.setdefault(key, value)
                output = operation.writes[0] if operation.writes else None
                if output is not None:
                    coordinate = self.tile_coordinate(output)
                    output_key = tuple(sorted(coordinate.items()))
                    if output_key in previous_output:
                        add_edge(previous_output[output_key], index)
                        compute_predecessor[index] = previous_output[output_key]
                    previous_output[output_key] = index
            elif isinstance(operation, Movement) and operation.op is DS_LOAD:
                definitions = []
                for transfer in operation.transfers:
                    descriptor = self.operation_descriptors[
                        operation._identity
                    ]
                    groups = self.operation_groups.get(operation._identity)
                    depth = self.quantities.realized_lead(
                        descriptor,
                        self.quantities.selected_lead(descriptor),
                    )
                    key, value, ordinal = self.register_occurrence(
                        transfer.local_tile,
                        placement_environment=environments[index],
                        prefetch_steps=depth,
                        groups=groups,
                    )
                    definitions.append(
                        (key, value, ordinal, resident.get(key))
                    )
                    ordinals[key][value] = ordinal
                    resident[key] = value
                reads.append((index, tuple(definitions)))

        first_read, defined = {}, defaultdict(set)
        for read_index, definitions in reads:
            for key, value, _ordinal, _old_value in definitions:
                first_read.setdefault(key, read_index)
                defined[key].add(value)
        carried = [
            (user, first_read[key])
            for key, values in users.items()
            if key in first_read
            for value, positions in values.items()
            if value not in defined[key]
            for user in positions
            if user > first_read[key]
        ]

        span_of = {
            key: [min(flat), max(flat)]
            for key, values in users.items()
            for flat in [[
                position
                for positions in values.values()
                for position in positions
            ]]
            if flat
        }
        program_order_has_no_apparent_hazard = (
            not carried
            and not any(
                span[0] < read_index < span[1]
                for read_index, definitions in reads
                for key, _value, _ordinal, _old_value in definitions
                for span in [span_of.get(key)]
                if span
            )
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
                for other, positions in users[key].items():
                    if (
                        other == value
                        or define_index.get(
                            (key, other), read_index
                        ) > read_index
                    ):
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
                    lower = [
                        item for item in candidates if item[0] < ordinal
                    ]
                    _previous_ordinal, previous = max(
                        lower or candidates, key=lambda item: item[0]
                    )
                    for user in users[key].get(previous, ()):
                        add_edge(user, read_index, wrap=not lower)

        for key_reads in reads_by_key.values():
            for (left, _left_value), (right, _right_value) in zip(
                key_reads, key_reads[1:]
            ):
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
                key: frozenset(values)
                for key, values in writes.items()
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
                    if (
                        defining_read is None
                        or defining_read > first_user
                    ):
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
                    self.theta,
                    descriptor,
                    coverage,
                    dict(seed_coord),
                )
                state[key] = frozenset(
                    value
                    for _position, value in entering
                    if value[0] == seed_trip
                    and geometry.coverage_carrier_of(
                        self.theta,
                        descriptor,
                        coverage,
                        dict(value[1]),
                    )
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
            all_computes = frozenset(
                index
                for index, operation in enumerate(operations)
                if isinstance(operation, Compute)
            )

            producers = defaultdict(list)
            for read_index, writes in read_writes.items():
                for key, values in writes.items():
                    for value in values:
                        producers[(key, value)].append(read_index)

            def freeze(state):
                return tuple(sorted(
                    (key, tuple(sorted(values)))
                    for key, values in state.items()
                ))

            def thaw(frozen):
                return {
                    key: frozenset(values) for key, values in frozen
                }

            @lru_cache(maxsize=None)
            def search(pending_reads, pending_computes, frozen_state):
                pending_reads = frozenset(pending_reads)
                pending_computes = frozenset(pending_computes)
                state = thaw(frozen_state)
                emitted = all_computes - pending_computes

                prefix = []
                while True:
                    ready = [
                        index
                        for index in pending_computes
                        if (
                            compute_predecessor.get(index) in emitted
                            or index not in compute_predecessor
                        )
                        if all(
                            value in state.get(key, ())
                            for key, value in requirements[index]
                        )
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
                    index
                    for index in pending_computes
                    if (
                        compute_predecessor.get(index) in emitted
                        or index not in compute_predecessor
                    )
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
                by_signature = {}
                for read_index in sorted(candidates):
                    signature = tuple(
                        sorted(read_writes[read_index].items())
                    )
                    by_signature.setdefault(signature, read_index)

                branches = {}
                for read_index in by_signature.values():
                    trial = dict(state)
                    clobbered = set()
                    for key, values in read_writes[read_index].items():
                        held = trial.get(key, frozenset())
                        clobbered.update(
                            (key, value) for value in held - values
                        )
                        trial[key] = values

                    restorable = 0
                    legal = True
                    for key, value in clobbered:
                        if not any(
                            index in pending_computes
                            for index in users[key].get(value, ())
                        ):
                            continue
                        restores = [
                            index
                            for index in producers.get((key, value), ())
                            if (
                                index in pending_reads
                                and index != read_index
                            )
                        ]
                        if not restores:
                            legal = False
                            break
                        restorable += 1
                    if not legal:
                        continue

                    newly_ready = sum(
                        1
                        for index in consumers
                        if all(
                            value in trial.get(key, ())
                            for key, value in requirements[index]
                        )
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
                priority = (
                    0 if isinstance(operations[index], Movement) else 1
                )
                heapq.heappush(ready, (priority, index))
        ordered = []
        while ready:
            _priority, index = heapq.heappop(ready)
            ordered.append(index)
            for target in sorted(edges[index]):
                indegree[target] -= 1
                if indegree[target] == 0:
                    priority = (
                        0
                        if isinstance(operations[target], Movement)
                        else 1
                    )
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
                    priority = (
                        0 if isinstance(operations[index], Movement) else 1
                    )
                    heapq.heappush(ready, (priority, index))
            ordered = []
            while ready:
                _priority, index = heapq.heappop(ready)
                ordered.append(index)
                for target in sorted(edges[index]):
                    indegree[target] -= 1
                    if indegree[target] == 0:
                        priority = (
                            0
                            if isinstance(operations[target], Movement)
                            else 1
                        )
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
                            for (
                                key,
                                _value,
                                _ordinal,
                                _old_value,
                            ) in definitions
                            for value_users in users[key].values()
                            if (
                                value_users
                                and min(
                                    positions[user]
                                    for user in value_users
                                )
                                < read_position
                                < max(
                                    positions[user]
                                    for user in value_users
                                )
                            )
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
                    "no value-safe refill schedule for this LoopOrder "
                    "and register-ring shape"
                )
            ordered = list(repaired)
        return (
            None
            if ordered == list(range(len(units)))
            else tuple(units[index] for index in ordered)
        )


def residue_stride(buffers: int, period: int) -> int:
    """Copy-coordinate stride for a ring that closes after several trips.

    The copied steady bodies enumerate the quotient cycle of the physical
    ring.  One trip advances ``period / gcd(buffers, period)`` positions in
    that cycle; the register-selection switch needs its inverse direction.
    """

    buffers = max(1, int(buffers))
    period = max(1, int(period))
    copies = max(1, buffers // gcd(buffers, period))
    return (-period // gcd(buffers, period)) % copies


class PhaseBuilder:
    """Own phase construction and post-emission LoopIR transforms."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.refill_order = RefillOrder(bundle)

    def place_and_retime(self, program):
        """Apply read shifts without assigning phase regions."""

        current = program
        for operation in tuple(operations(current)):
            advance, _span, _position, replacements = (
                self.bundle.read_retiming.get(
                    operation._identity,
                    (0, 1, 0, {}),
                )
            )
            if advance:
                current = rewrite_operation(
                    current,
                    operation,
                    lambda node, replacements=replacements: (
                        substitute_operation(node, replacements)
                    ),
                )
        return current

    @staticmethod
    def _operation_map(body):
        result = {}
        for node in walk(body):
            if isinstance(node, (Movement, Compute)):
                result.setdefault(node._identity, node)
        return result

    @classmethod
    def _phase_body(
        cls, body, include, variants, collapse_identities=frozenset()
    ):
        output = []
        for node in body:
            if isinstance(node, (Movement, Compute)):
                if include(node._identity):
                    output.append(variants.get(node._identity, node))
                continue
            if isinstance(node, Region):
                output.append(node)
                continue
            if isinstance(node, Loop):
                child = cls._phase_body(
                    node.body, include, variants, collapse_identities)
                if child:
                    output.append(Loop(node.axis, node.lo, node.hi, child))
                continue
            if isinstance(node, Let):
                child = cls._phase_body(
                    node.body, include, variants, collapse_identities)
                if child:
                    output.append(Let(node.axis, node.value, child))
                continue
            if isinstance(node, Cond):
                identities = {
                    operation._identity
                    for operation in walk((node,))
                    if isinstance(operation, (Movement, Compute))
                }
                selected = identities & collapse_identities
                if len(identities) == 1 and selected:
                    identity = next(iter(selected))
                    if include(identity):
                        output.append(variants[identity])
                    continue
                then_body = cls._phase_body(
                    node.then_body, include, variants, collapse_identities)
                else_body = cls._phase_body(
                    node.else_body, include, variants, collapse_identities)
                if then_body or else_body:
                    output.append(Cond(node.pred, then_body, else_body))
                continue
            if isinstance(node, Switch):
                cases = tuple(
                    (
                        value,
                        cls._phase_body(
                            case, include, variants, collapse_identities),
                    )
                    for value, case in node.cases
                )
                otherwise = cls._phase_body(
                    node.otherwise, include, variants, collapse_identities)
                if any(case for _value, case in cases) or otherwise:
                    output.append(Switch(node.expression, cases, otherwise))
        return tuple(output)

    def _construct_axis_pipeline(
        self, program, loop, specs, *, fills=(), suppress_drain=False
    ):
        originals = self._operation_map(loop.body)
        depths = {}
        variants = {}
        for operation, depth in specs:
            if operation._identity not in originals:
                raise RuntimeError(
                    "pipeline operation is not inside the selected Loop")
            if depth <= 0:
                continue
            depths[operation._identity] = int(depth)
            variants[operation._identity] = substitute_operation(
                originals[operation._identity],
                {loop.axis: loop.axis + int(depth)},
            )
        maximum = max(depths.values(), default=0)
        if maximum == 0:
            return program

        prologue = []
        for step in range(maximum):
            threshold = maximum - 1 - step
            included = {
                identity for identity, depth in depths.items()
                if depth > threshold
            }
            body = self._phase_body(
                loop.body,
                lambda identity, included=included: identity in included,
                variants,
            )
            if body:
                prologue.append(
                    Let(loop.axis, loop.lo + step - maximum, body))
        if fills:
            # The fills read the first iteration's chunk.
            prologue.append(Let(loop.axis, loop.lo, tuple(fills)))

        steady_hi = loop.hi if suppress_drain else loop.hi - maximum
        steady = Loop(
            loop.axis,
            loop.lo,
            steady_hi,
            self._phase_body(
                loop.body, lambda _identity: True, variants),
        )

        if suppress_drain:
            replacement = (
                Region(PROLOGUE),
                *prologue,
                Region(STEADY),
                steady,
            )
            return replace(program, loop, replacement)

        selected = set(depths)
        drain = []
        for step in range(maximum):
            limit = maximum - 1 - step
            included = {
                identity for identity, depth in depths.items()
                if depth <= limit
            }
            drain_variants = {
                **originals,
                **{
                    identity: variants[identity]
                    for identity in included
                },
            }
            collapse_identities = frozenset()
            if step + 1 == maximum and self.bundle.suppressed_reads:
                drain_variants.update(self.bundle.suppressed_reads)
                collapse_identities = frozenset(
                    self.bundle.suppressed_reads)
            body = self._phase_body(
                loop.body,
                lambda identity, included=included: (
                    identity not in selected or identity in included
                ),
                drain_variants,
                collapse_identities=collapse_identities,
            )
            if body:
                drain.append(
                    Let(loop.axis, loop.hi - maximum + step, body))

        replacement = Cond(
            loop.hi - loop.lo >= maximum,
            (
                Region(PROLOGUE),
                *prologue,
                Region(STEADY),
                steady,
                Region(DRAIN),
                *drain,
            ),
            self._short_arm(program, loop),
        )
        return replace(program, loop, (replacement,))

    def construct_pipelines(self, program):
        """Construct every runtime-axis pipeline directly from the operation bundle.

        The preloaded register fills feed the first reads of the innermost
        pipeline, so only its prologue carries them.
        """

        current = program
        fills = self.bundle.fill_reads
        for descriptor in reversed(self.bundle.theta.ord):
            if descriptor.extent.constant_value != 0:
                continue
            axis = self.bundle.axis_by_name[descriptor.name]
            specs = tuple(
                (
                    operation,
                    int(
                        self.bundle.operation_offsets[
                            operation._identity
                        ][descriptor.name]
                    ),
                )
                for operation in operations(current)
                if int(
                    self.bundle.operation_offsets.get(
                        operation._identity, {}
                    ).get(descriptor.name, 0)
                    or 0
                )
                > 0
            )
            if not specs:
                continue
            loop = find_loop(current, axis)
            current = self._construct_axis_pipeline(
                current,
                loop.node,
                specs,
                fills=fills,
                suppress_drain=self.bundle.theta.suppress_no_load_loop,
            )
            fills = ()
        return current

    @staticmethod
    def _is_tensor_load(operation):
        return (
            isinstance(operation, Movement)
            and operation.op is TENSOR_LOAD
        )

    def _deferred_copies(self, program):
        """Tensor loads a steady loop carries at its end, not its copy-first ones."""

        return tuple(
            operation
            for operation in operations(program)
            if (
                self._is_tensor_load(operation)
                and not any(
                    transfer.local_tile.operand.name
                    in self.bundle.copy_first
                    for transfer in operation.transfers
                )
            )
        )

    def _unroll_copies(self, program, region):
        return _unroll_runs(
            program,
            regions=region,
            selector=self._is_tensor_load,
            key=self._copy_order_key,
        )

    def _short_arm(self, program, loop):
        """The SHORT arm, built from the original loop rather than patched later.

        Later axes pipeline the steady copy of an inner loop, not this arm,
        so the arm can be finished as it is created: original reads, simplified
        guards, hoisted loads, unrolled runs.
        """

        fragment = Program(
            program.params,
            program.axes,
            program.operands,
            (
                Region(SHORT),
                Loop(loop.axis, loop.lo, loop.hi, loop.body),
            ),
            program.agents,
        )
        return self._construct_short(fragment).body

    def _construct_short(self, program):
        program = _rewrite_region(
            program,
            SHORT,
            {
                operation._identity: operation
                for operation in self.bundle.read_operations
            },
        )
        program = self._simplify_short_guards(
            program,
            self.bundle.read_operations,
        )
        program = _hoist_region(
            program,
            regions=SHORT,
            operations=self.bundle.read_operations,
        )
        program = _hoist_region(
            program,
            regions=SHORT,
            operations=tuple(
                operation
                for operation in operations(program)
                if self._is_tensor_load(operation)
            ),
        )
        return self._unroll_copies(program, SHORT)

    def merge_prologue(self, program):
        """Unroll the prologue built as peels together with preloaded fills."""

        program = _unroll_region(
            program,
            region=PROLOGUE,
            selector=lambda operation: (
                isinstance(operation, Movement)
                and operation.op is DS_LOAD
            ),
            key=self._prefetch_order_key,
        )
        return self._unroll_copies(program, PROLOGUE)

    def finish_steady(self, program):
        """The steady phase: deferred copies, then materialized copy runs."""

        program = _defer_loops(
            program,
            regions=STEADY,
            operations=self._deferred_copies(program),
        )
        return self._unroll_copies(program, STEADY)

    def finish_drain(self, program):
        """The drain phase. Its last step already carries the suppressed reads."""

        return self._unroll_copies(program, DRAIN)

    def copy_steady(self, program, copies):
        """Materialize N steady copies and the generic ring residue switch."""

        if not isinstance(copies, int) or isinstance(copies, bool) \
                or copies < 1:
            raise TypeError("steady copy count must be a positive integer")
        if copies == 1:
            return program
        copy_axis = Axis("_steady_copy", copies)
        changed = 0

        def edit_body(body, active=None):
            nonlocal changed
            current = active
            output = []
            for node in body:
                if isinstance(node, Region):
                    current = node.tag
                    output.append(node)
                    continue
                if isinstance(node, Loop):
                    child = edit_body(node.body, current)
                    if current is STEADY and node.hi.free_params():
                        child = tuple(
                            Let(copy_axis, index, child)
                            for index in range(copies)
                        )
                        changed += 1
                    node = Loop(node.axis, node.lo, node.hi, child)
                elif isinstance(node, Cond):
                    node = Cond(
                        node.pred,
                        edit_body(node.then_body, current),
                        edit_body(node.else_body, current),
                    )
                elif isinstance(node, Let):
                    node = Let(
                        node.axis,
                        node.value,
                        edit_body(node.body, current),
                    )
                elif isinstance(node, Switch):
                    node = Switch(
                        node.expression,
                        tuple(
                            (value, edit_body(case, current))
                            for value, case in node.cases
                        ),
                        edit_body(node.otherwise, current),
                    )
                output.append(node)
            return tuple(output)

        body = edit_body(program.body)
        if changed != 1:
            raise RuntimeError(
                f"expected one symbolic steady Loop, found {changed}")
        program.axes = (*program.axes, copy_axis)
        program = program.with_body(body, check=False)
        return self._materialize_ring_residue(program, copies, copy_axis)

    def nested_pap(self, program):
        """Pipeline the second runtime loop that encloses the finished pipeline.

        The enclosing loop (a persistent tile loop) is pipelined by one chunk
        across trips:

        - Outer ``PROLOGUE`` issues the first tile's chunk-0 ``TENSOR_LOAD``s
          (guarded by ``T >= 1``).
        - Every inner ``PROLOGUE`` (and ``SHORT`` trip 0) drops those chunk-0
          ``TENSOR_LOAD``s because they were already issued before the tile
          began.
        - Outer ``STEADY`` (``tile in [0, tile_extent - 1)``) prepends the next
          tile's chunk-0 ``TENSOR_LOAD``s (at ``tile + 1, iter = 0``) to the
          last inner ``DRAIN`` step (and the final ``SHORT`` trip), overlapping
          them with the current tile's final drain compute.
        - Outer ``DRAIN`` (``at tile = tile_extent - 1``) runs the last tile
          with no next-tile prefetch.
        - Outer ``SHORT`` is the zero-tile case.
        """

        enclosing = tuple(
            node for node in _runtime_loops(program.body)
            if any(isinstance(item, Region) for item in walk(node.body))
        )
        if len(enclosing) != 1:
            raise RuntimeError(
                "NestedPapShape expects one runtime loop around the "
                f"pipeline, found {len(enclosing)}"
            )
        outer = enclosing[0]

        def split_sections(body):
            sections = []
            current_tag = None
            current_nodes = []
            for node in body:
                if isinstance(node, Region):
                    if current_tag is not None or current_nodes:
                        sections.append((current_tag, tuple(current_nodes)))
                    current_tag = node.tag
                    current_nodes = []
                else:
                    current_nodes.append(node)
            if current_tag is not None or current_nodes:
                sections.append((current_tag, tuple(current_nodes)))
            return sections

        inner_conds = tuple(
            node for node in outer.body
            if isinstance(node, Cond)
            and any(
                isinstance(item, Region) and item.tag is PROLOGUE
                for item in node.then_body
            )
        )
        if len(inner_conds) > 1:
            raise RuntimeError(
                "NestedPapShape expects at most one inner pipeline Cond "
                f"inside the enclosing loop, found {len(inner_conds)}"
            )
        inner_cond = inner_conds[0] if inner_conds else None
        inner_sections = split_sections(
            inner_cond.then_body if inner_cond is not None else outer.body
        )
        steady_loops = tuple(
            node
            for tag, nodes in inner_sections
            if tag is STEADY
            for node in _runtime_loops(nodes)
        )
        if len(steady_loops) != 1:
            raise RuntimeError(
                "NestedPapShape expects one inner steady runtime loop, "
                f"found {len(steady_loops)}"
            )
        inner_axis = steady_loops[0].axis

        def is_chunk0_tensor_load(node):
            if not self._is_tensor_load(node):
                return False
            matched = False
            for transfer in node.transfers:
                for axis, expr in zip(
                    transfer.local_tile.operand.axes,
                    transfer.local_tile.indices,
                ):
                    if axis is inner_axis:
                        if expr.constant_value != 0:
                            return False
                        matched = True
            return matched

        chunk0_loads = tuple(
            node
            for tag, nodes in inner_sections
            if tag is PROLOGUE
            for node in nodes
            if is_chunk0_tensor_load(node)
        )
        if not chunk0_loads:
            raise RuntimeError(
                "NestedPapShape expects chunk-0 TENSOR_LOADs in the inner "
                "PROLOGUE"
            )

        cold_loads = tuple(
            substitute_operation(op, {outer.axis: outer.lo})
            for op in chunk0_loads
        )
        next_loads = tuple(
            substitute_operation(op, {outer.axis: outer.axis + 1})
            for op in chunk0_loads
        )

        def rewrite_sections(sections, *, prefetch_next):
            has_drain = any(tag is DRAIN for tag, _nodes in sections)
            rebuilt = []
            for tag, nodes in sections:
                if tag is not None:
                    rebuilt.append(Region(tag))
                if tag is PROLOGUE:
                    rebuilt.extend(
                        node for node in nodes
                        if not is_chunk0_tensor_load(node)
                    )
                elif tag is DRAIN and prefetch_next:
                    last_let = max(
                        (
                            index
                            for index, node in enumerate(nodes)
                            if isinstance(node, Let)
                            and node.axis is inner_axis
                        ),
                        default=None,
                    )
                    if last_let is None:
                        raise RuntimeError(
                            "NestedPapShape requires a DRAIN step binding the "
                            "inner runtime axis to host next-tile prefetches"
                        )
                    for index, node in enumerate(nodes):
                        if index == last_let:
                            rebuilt.append(
                                Let(
                                    node.axis,
                                    node.value,
                                    (*next_loads, *node.body),
                                )
                            )
                        else:
                            rebuilt.append(node)
                elif tag is STEADY and prefetch_next and not has_drain:
                    rebuilt.extend(nodes)
                    rebuilt.extend(next_loads)
                else:
                    rebuilt.extend(nodes)
            return tuple(rebuilt)

        if inner_cond is not None:
            def rewrite_short(else_body, *, prefetch_next):
                output = []
                for node in else_body:
                    if isinstance(node, Loop) and node.axis is inner_axis:
                        rebuilt = []
                        if prefetch_next:
                            rebuilt.append(
                                Cond(
                                    inner_axis == inner_axis.extent - 1,
                                    next_loads,
                                    (),
                                )
                            )
                        for item in node.body:
                            if self._is_tensor_load(item):
                                rebuilt.append(
                                    Cond(inner_axis >= 1, (item,), ())
                                )
                            else:
                                rebuilt.append(item)
                        output.append(
                            Loop(node.axis, node.lo, node.hi, tuple(rebuilt))
                        )
                    else:
                        output.append(node)
                return tuple(output)

            def rewrite_inner_body(*, prefetch_next):
                rewritten_cond = Cond(
                    inner_cond.pred,
                    rewrite_sections(
                        inner_sections, prefetch_next=prefetch_next
                    ),
                    rewrite_short(
                        inner_cond.else_body, prefetch_next=prefetch_next
                    ),
                )
                return tuple(
                    rewritten_cond if node is inner_cond else node
                    for node in outer.body
                )
        else:
            def rewrite_inner_body(*, prefetch_next):
                return rewrite_sections(
                    inner_sections, prefetch_next=prefetch_next
                )

        last = outer.hi - 1
        steady_body = rewrite_inner_body(prefetch_next=True)
        drain_body = rewrite_inner_body(prefetch_next=False)
        replacement = Cond(
            outer.hi - outer.lo >= 1,
            (
                Region(PROLOGUE),
                Cond(inner_axis.extent >= 1, cold_loads, ()),
                Region(STEADY),
                Loop(outer.axis, outer.lo, last, steady_body),
                Region(DRAIN),
                Let(outer.axis, last, drain_body),
            ),
            (Region(SHORT),),
        )
        return replace(program, outer, (replacement,))

    def rap_prepare_last_section(self, program):
        """Attach the suppressed-read last-section body before ``refill``.

        Under RAP, the last resident k-tile (``iter = R - 1``) drops lookahead
        ``DS_LOAD``s that would cross past ``iter = R - 1`` and wrap into slot 0
        of the resident VGPR block.  Building that body before ``refill`` lets
        ``refill`` schedule both the normal sections and the final section with
        identical register-hazard logic.
        """

        R = int(self.bundle.theta.rap_resident_ktiles)
        if R < 1:
            raise RuntimeError(
                f"RapLoopShape requires rap_resident_ktiles >= 1, got {R}"
            )
        reduction = self.bundle.theta.reduction_chunk_mode()
        iter_axis = self.bundle.axis_by_name[reduction.name]
        steady_loop = find_loop(program, iter_axis).node
        if self.bundle.suppressed_reads:
            last_body = self._phase_body(
                steady_loop.body,
                lambda _identity: True,
                dict(self.bundle.suppressed_reads),
                collapse_identities=frozenset(self.bundle.suppressed_reads),
            )
        else:
            last_body = steady_loop.body
        return replace(
            program,
            steady_loop,
            (
                steady_loop,
                Region(DRAIN),
                Let(iter_axis, R - 1, last_body),
            ),
        )

    def rap_pipeline(self, program):
        """Unroll RAP's static-bounded K sections and split fill vs reuse tiles.

        Produces the two-level persistent nest matching ULM0 RAP:

        - Outer ``for resident in [0, G)`` (refill loop, ``PersistentLoopStart``):
          - ``at reuse=0`` (fill tile): loads both resident and non-resident
            operands across ``R`` static K sections ``iter = 0 .. R - 1`` with
            nested early-exit guards ``T > k``, then stores ``C``.
          - ``for reuse in [1, U)`` (reuse loop, ``RAP_IterN``): omits all
            ``TENSOR_LOAD`` transfers and ``DS_LOAD``s of the resident
            operand(s), reading ``A[resident, iter=k, ...]`` (or ``B``) directly
            from registers across the same ``R`` static K sections.

        In both copies, prefetches at ``k + d >= R`` are dropped statically and
        section ``R - 1`` uses the suppressed-read body prepared before refill.
        """

        theta = self.bundle.theta
        R = int(theta.rap_resident_ktiles)
        resident_names = frozenset(theta.rap_resident_operands())
        if not resident_names:
            raise RuntimeError(
                "RapLoopShape requires at least one resident operand"
            )
        resident_axis = self.bundle.axis_by_name["resident"]
        reuse_axis = self.bundle.axis_by_name["reuse"]
        reduction = theta.reduction_chunk_mode()
        iter_axis = self.bundle.axis_by_name[reduction.name]

        resident_loop = find_loop(program, resident_axis).node
        reuse_loop = find_loop(program, reuse_axis).node

        sections = []
        current_tag = None
        current_nodes = []
        for node in reuse_loop.body:
            if isinstance(node, Region):
                if current_tag is not None or current_nodes:
                    sections.append((current_tag, tuple(current_nodes)))
                current_tag = node.tag
                current_nodes = []
            else:
                current_nodes.append(node)
        if current_tag is not None or current_nodes:
            sections.append((current_tag, tuple(current_nodes)))

        prologue_nodes = ()
        steady_body = None
        last_body = None
        stores = []
        for tag, nodes in sections:
            if tag is PROLOGUE:
                prologue_nodes = nodes
            elif tag is STEADY:
                for node in nodes:
                    if isinstance(node, Loop) and node.axis is iter_axis:
                        steady_body = node.body
                    else:
                        stores.append(node)
            elif tag is DRAIN:
                for node in nodes:
                    if isinstance(node, Let) and node.axis is iter_axis and last_body is None:
                        last_body = node.body
                    else:
                        stores.append(node)
            else:
                stores.extend(nodes)
        if steady_body is None or last_body is None:
            raise RuntimeError(
                "RapLoopShape expects STEADY and prepared DRAIN sections for iter"
            )
        stores = tuple(stores)

        def filter_body(nodes, *, k=None, drop_resident=False):
            output = []
            for node in nodes:
                if isinstance(node, Movement):
                    if node.op is DS_LOAD:
                        if drop_resident and (
                            node.transfers[0].local_tile.operand.name
                            in resident_names
                        ):
                            continue
                        output.append(node)
                        continue
                    if node.op is TENSOR_LOAD:
                        if k is not None:
                            offset = int(
                                self.bundle.operation_offsets.get(
                                    node._identity, {}
                                ).get(iter_axis.name, 0)
                                or 0
                            )
                            if k + offset >= R:
                                continue
                        if drop_resident:
                            kept = tuple(
                                transfer
                                for transfer in node.transfers
                                if transfer.local_tile.operand.name
                                not in resident_names
                            )
                            if not kept:
                                continue
                            if len(kept) != len(node.transfers):
                                node = Movement(
                                    node.op,
                                    kept,
                                    node.completion,
                                    effect=node.effect,
                                    _identity=node._identity,
                                )
                        output.append(node)
                        continue
                    output.append(node)
                elif isinstance(node, Compute):
                    output.append(node)
                elif isinstance(node, Loop):
                    child = filter_body(
                        node.body, k=k, drop_resident=drop_resident
                    )
                    if child:
                        output.append(Loop(node.axis, node.lo, node.hi, child))
                elif isinstance(node, Let):
                    child = filter_body(
                        node.body, k=k, drop_resident=drop_resident
                    )
                    if child:
                        output.append(Let(node.axis, node.value, child))
                elif isinstance(node, Cond):
                    then_body = filter_body(
                        node.then_body, k=k, drop_resident=drop_resident
                    )
                    else_body = filter_body(
                        node.else_body, k=k, drop_resident=drop_resident
                    )
                    if then_body or else_body:
                        output.append(Cond(node.pred, then_body, else_body))
                elif isinstance(node, Switch):
                    cases = tuple(
                        (
                            value,
                            filter_body(
                                case, k=k, drop_resident=drop_resident
                            ),
                        )
                        for value, case in node.cases
                    )
                    otherwise = filter_body(
                        node.otherwise, k=k, drop_resident=drop_resident
                    )
                    if any(case for _value, case in cases) or otherwise:
                        output.append(
                            Switch(node.expression, cases, otherwise)
                        )
                else:
                    output.append(node)
            return tuple(output)

        pap = bool(theta.prefetch_across_persistent)
        chunk0_loads = ()
        tile_prologue_nodes = prologue_nodes
        if pap:
            def is_chunk0_tensor_load(node):
                if not self._is_tensor_load(node):
                    return False
                matched = False
                for transfer in node.transfers:
                    for axis, expr in zip(
                        transfer.local_tile.operand.axes,
                        transfer.local_tile.indices,
                    ):
                        if axis is iter_axis:
                            if expr.constant_value != 0:
                                return False
                            matched = True
                return matched

            chunk0_loads = tuple(
                node for node in prologue_nodes if is_chunk0_tensor_load(node)
            )
            if not chunk0_loads:
                raise RuntimeError(
                    "RapLoopShape with PrefetchAcrossPersistent expects "
                    "chunk-0 TENSOR_LOADs in PROLOGUE"
                )
            tile_prologue_nodes = tuple(
                node
                for node in prologue_nodes
                if not is_chunk0_tensor_load(node)
            )

        def build_tile_body(*, drop_resident, pap_nodes=()):
            prologue = filter_body(
                tile_prologue_nodes, k=None, drop_resident=drop_resident
            )
            chain = ()
            for k in range(R - 1, -1, -1):
                raw_body = last_body if k == R - 1 else steady_body
                sec_body = filter_body(
                    raw_body, k=k, drop_resident=drop_resident
                )
                step = (Let(iter_axis, k, sec_body), *chain)
                chain = (Cond(iter_axis.extent > k, step, ()),)
            return (
                Region(PROLOGUE),
                *prologue,
                Region(STEADY),
                *chain,
                *pap_nodes,
                *stores,
            )

        if not pap:
            fill_body = build_tile_body(drop_resident=False)
            reuse_body = build_tile_body(drop_resident=True)
            replacement = (
                Let(reuse_loop.axis, reuse_loop.lo, fill_body),
                Loop(
                    reuse_loop.axis,
                    reuse_loop.lo + 1,
                    reuse_loop.hi,
                    reuse_body,
                ),
            )
            return replace(program, reuse_loop, replacement)

        cold_loads = tuple(
            substitute_operation(
                op,
                {resident_axis: resident_loop.lo, reuse_axis: reuse_loop.lo},
            )
            for op in chunk0_loads
        )
        fill_next_reuse = tuple(
            substitute_operation(op, {reuse_axis: reuse_loop.lo + 1})
            for op in chunk0_loads
        )
        reuse_next_reuse = tuple(
            substitute_operation(op, {reuse_axis: reuse_axis + 1})
            for op in chunk0_loads
        )
        next_fill = tuple(
            substitute_operation(
                op,
                {
                    resident_axis: resident_axis + 1,
                    reuse_axis: reuse_loop.lo,
                },
            )
            for op in chunk0_loads
        )
        fill_pap = (
            Cond(
                iter_axis.extent >= 1,
                (
                    Cond(
                        reuse_loop.hi > reuse_loop.lo + 1,
                        fill_next_reuse,
                        (
                            Cond(
                                resident_axis + 1 < resident_loop.hi,
                                next_fill,
                                (),
                            ),
                        ),
                    ),
                ),
                (),
            ),
        )
        reuse_pap = (
            Cond(
                iter_axis.extent >= 1,
                (
                    Cond(
                        reuse_axis + 1 < reuse_loop.hi,
                        reuse_next_reuse,
                        (
                            Cond(
                                resident_axis + 1 < resident_loop.hi,
                                next_fill,
                                (),
                            ),
                        ),
                    ),
                ),
                (),
            ),
        )
        fill_body = build_tile_body(drop_resident=False, pap_nodes=fill_pap)
        reuse_body = build_tile_body(drop_resident=True, pap_nodes=reuse_pap)
        nested = Loop(
            resident_axis,
            resident_loop.lo,
            resident_loop.hi,
            (
                Let(reuse_axis, reuse_loop.lo, fill_body),
                Loop(
                    reuse_axis,
                    reuse_loop.lo + 1,
                    reuse_loop.hi,
                    reuse_body,
                ),
            ),
        )
        replacement = Cond(
            resident_loop.hi - resident_loop.lo >= 1,
            (
                Region(PROLOGUE),
                Cond(iter_axis.extent >= 1, cold_loads, ()),
                Region(STEADY),
                nested,
            ),
            (Region(SHORT),),
        )
        return replace(program, resident_loop, (replacement,))

    def refill(self, program):
        """Refill ordering, owned by the shape and applied after its phases."""

        if self.bundle.needs_refill_schedule:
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
                schedule=self.refill_order.schedule,
            )
        if not any(isinstance(node, Region) for node in walk(program)):
            program = program.with_body(
                (Region(STEADY), *program.body),
                check=False,
            )
        return program

    def _prefetch_order_key(self, operation):
        descriptor = self.bundle.operation_descriptors[
            operation._identity
        ]
        tile = operation.transfers[0].local_tile
        by_axis = {
            axis.name: expression.constant_value
            for axis, expression in zip(
                tile.operand.axes, tile.indices
            )
        }
        coordinate = tuple(
            int(by_axis.get(axis.name) or 0)
            for axis in self.bundle.theta.inner_axes()
        )
        return (
            coordinate,
            self.bundle.copy_rank.get(
                descriptor.name, len(self.bundle.copy_rank)
            ),
            geometry.frag_regs(self.bundle.theta, descriptor),
            self.bundle.operand_order[descriptor.name],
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
                for axis in self.bundle.theta.ord
            ))
        unit = tuple(
            transfer.local_tile.operand.name
            for transfer in operation.transfers
        )
        return (
            min(coordinates),
            min(
                self.bundle.copy_rank.get(
                    name, len(self.bundle.copy_rank)
                )
                for name in unit
            ),
            sum(
                geometry.operand_tile_bytes(
                    self.bundle.theta,
                    self.bundle.theta.op(name),
                )
                // max(1, self.bundle.theta.op(name).split)
                for name in unit
            ),
            min(self.bundle.operand_order[name] for name in unit),
        )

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
            operation._identity for operation in selected_operations
        }

        def selected(nodes):
            return [
                node
                for node in walk(nodes)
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
                        }
                        == {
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
                                        for (
                                            coordinate,
                                            expression,
                                        ) in enumerate(tile.indices):
                                            coordinates.setdefault(
                                                (
                                                    tile.operand,
                                                    coordinate,
                                                ),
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
                                                expression.evaluate(
                                                    environment
                                                )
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
                                        operation.reads
                                        + operation.writes
                                    )
                                    for expression in tile.indices
                                    for axis in expression.free_axes()
                                )
                        guards = tuple(
                            axis
                            for axis in predicate.free_axes()
                            if id(axis) not in active_ids
                        )
                        bare = tuple(
                            axis
                            for axis in guards
                            if self._guard_value(
                                predicate, axis
                            )
                            is not None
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
                    node.otherwise = edit_body(
                        node.otherwise, current
                    )
                output.append(node)
            return tuple(output)

        return program.with_body(
            edit_body(program.body), check=False
        )

    def _ring_residue(self, copies):
        strides = set()
        for operand in self.bundle.read_operands:
            if not geometry.vgpr_subdivided(
                self.bundle.theta, operand
            ):
                continue
            positions = ring_positions(self.bundle.theta, operand)
            for group in operand.fragment.groups():
                buffers = self.bundle.quantities.register_buffers(
                    operand, group)
                turns = max(
                    1,
                    buffers // gcd(buffers, max(1, positions)),
                )
                if turns == copies and turns > 1:
                    strides.add(residue_stride(buffers, positions))
        # Rings of one depth need not walk at one rate, so a merged companion names its own
        # stride; `copies` and the step are coprime, so each is a unit that relabels the same
        # cycle, and the dispatch gives every case the same body.
        return min(strides, default=None)

    def _materialize_ring_residue(self, program, copies, copy_axis):
        stride = self._ring_residue(copies)
        if stride is None:
            return program
        if copy_axis is None:
            raise RuntimeError(
                "ring-residue materialization requires a steady-copy axis"
            )
        copy_steps = tuple(
            node
            for node in walk(program)
            if isinstance(node, Let) and node.axis is copy_axis
        )
        if len(copy_steps) != copies:
            raise RuntimeError(
                "ring-residue materialization requires one Let per steady copy"
            )

        summation = set(
            geometry.summation_names(self.bundle.theta)
        )
        first_body = copy_steps[0].body
        # The dispatch sits in a reduction Loop, and an axis at extent 1 never gets one.
        reduction_axes = tuple(
            self.bundle.axis_by_name[axis.name]
            for axis in self.bundle.theta.stepping_axes()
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
                raise RuntimeError(
                    "ring-residue materialization has no finite shape Loop"
                )
            target = shape_loops[0]
            residue = stride * copy_axis % copies
            dispatch = Switch(
                residue,
                tuple((value, (target,)) for value in range(copies)),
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
            node
            for node in walk(copy_steps[0].body)
            if isinstance(node, Loop)
            and any(
                node.axis is axis for axis in reduction_axes
            )
        )
        target = next(
            (
                node
                for axis in reversed(reduction_axes)
                for node in reduction_loops
                if node.axis is axis
            ),
            None,
        )
        if target is None:
            raise RuntimeError(
                "ring-residue materialization has no reduction shape Loop"
            )

        # The selector sums every inner summation axis. An axis whose loop is
        # gone and whose extent is 1 can only be 0, so it contributes nothing;
        # naming it would make the Switch unresolvable. Any other unbound axis
        # still varies, and one selector cannot say which value a copy is at.
        bound = {
            node.axis
            for node in walk(first_body)
            if isinstance(node, Loop)
        }
        loop_iters = 1
        position = Expr.constant(0)
        step = 1
        for axis in reversed(reduction_axes):
            extent = max(1, int(axis.extent.constant_value))
            if axis in bound:
                position = position + step * axis
            elif extent != 1:
                raise RuntimeError(
                    f"residue axis {axis.name} has extent {extent} "
                    "but no loop binds it"
                )
            step *= extent
            loop_iters *= extent
        residue = step * (copy_axis * loop_iters + position) % copies
        dispatch = Switch(
            residue,
            tuple((value, target.body) for value in range(copies)),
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


class LoopShape(ABC):
    """Base class for ordered, priority-selectable loop-shape plugins."""

    _registry = []
    _registration_order = itertools.count()

    @classmethod
    def register(cls, shape_type, *, priority=0):
        """Register a shape and return an opaque token for later removal."""

        if not isinstance(shape_type, type) \
                or not issubclass(shape_type, LoopShape):
            raise TypeError("registered shape must derive from LoopShape")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("shape priority must be an int")
        token = object()
        cls._registry.append((
            -priority,
            next(cls._registration_order),
            token,
            shape_type,
        ))
        return token

    @classmethod
    def unregister(cls, token):
        """Remove exactly the registration represented by ``token``."""

        before = len(cls._registry)
        cls._registry[:] = [
            entry for entry in cls._registry if entry[2] is not token
        ]
        if len(cls._registry) == before:
            raise KeyError("unknown LoopShape registration")

    @classmethod
    def find(cls, context):
        """Select the first matching registered shape, then the fallback."""

        for _priority, _order, _token, shape_type in sorted(
            cls._registry
        ):
            shape = shape_type.from_context(context)
            if shape is not None:
                return shape
        return cls.fallback(context)

    @classmethod
    def fallback(cls, context):
        """The explicit fallback, intentionally outside the registry."""

        return StandardPipelineShape()

    @classmethod
    def from_context(cls, context):
        return cls() if cls.matches(context) else None

    @classmethod
    def matches(cls, context):
        return False

    @abstractmethod
    def construct(self, program, phases):
        """Construct one shape and return its LoopIR Program."""
        ...


class StandardPipelineShape(LoopShape):
    """Build the pipeline by phase, not by a chain of whole-program rewrites.

    ``construct_pipelines`` lays down one prologue (peels and fills), one
    steady, and one drain per runtime axis (the last drain step already
    uses the suppressed reads), and a finished SHORT arm where the trip is
    shorter than the peel.  Each phase method then finishes only its own
    region: prologue unroll, steady, and drain.  Refill ordering runs after
    the phases.  ``nest`` runs last, on the finished pipeline, so a shape
    that pipelines an enclosing runtime loop wraps a complete pipeline.
    """

    def construct(self, program, phases):
        program = phases.construct_pipelines(program)
        program = self.prologue(program, phases)
        program = self.steady(program, phases)
        program = self.drain(program, phases)
        program = self.refill(program, phases)
        return self.nest(program, phases)

    def nest(self, program, phases):
        return program

    def prologue(self, program, phases):
        return phases.merge_prologue(program)

    def steady(self, program, phases):
        return phases.finish_steady(program)

    def drain(self, program, phases):
        return phases.finish_drain(program)

    def refill(self, program, phases):
        return phases.refill(program)


class CopyLoopShape(StandardPipelineShape):
    """Steady phase replicated ``copies`` times, with ring-residue dispatch."""

    def __init__(self, copies: int):
        self.copies = copies

    @classmethod
    def from_context(cls, context):
        copies = max(
            1,
            int(context.bundle.quantities.steady_copy_count()),
        )
        return cls(copies) if copies > 1 else None

    def steady(self, program, phases):
        program = super().steady(program, phases)
        return phases.copy_steady(program, self.copies)


def _runtime_loops(body):
    """Loops whose trip count is a runtime parameter."""

    return tuple(
        node for node in walk(body)
        if isinstance(node, Loop) and node.hi.free_params()
    )


class PersistentLoopShape(CopyLoopShape):
    """A second runtime loop around the pipelined one, without cross-trip pipelining.

    Selected when an enclosing runtime loop (such as ``persist``) wraps the
    inner pipelined loop and does not pipeline across trips (no PAP).  The
    inner loop gets the ordinary (or copied) pipeline; the enclosing loop stays
    a plain dynamic ``Loop`` around it.
    """

    @classmethod
    def from_context(cls, context):
        if context.bundle.theta.reuse_across_persistent:
            return None
        if context.bundle.theta.prefetch_across_persistent:
            return None
        body = context.bundle.body
        if not any(
            _runtime_loops(loop.body) for loop in _runtime_loops(body)
        ):
            return None
        return cls(max(
            1,
            int(context.bundle.quantities.steady_copy_count()),
        ))


class NestedPapShape(CopyLoopShape):
    """A second runtime loop around the pipelined one, pipelined across trips.

    Selected when an enclosing runtime loop wraps the inner pipelined loop
    and ``theta.prefetch_across_persistent`` is enabled.  The inner loop gets
    the ordinary (or copied) pipeline; ``nest`` then pipelines the enclosing
    loop around it.
    """

    @classmethod
    def from_context(cls, context):
        if context.bundle.theta.reuse_across_persistent:
            return None
        if not context.bundle.theta.prefetch_across_persistent:
            return None
        body = context.bundle.body
        if not any(
            _runtime_loops(loop.body) for loop in _runtime_loops(body)
        ):
            return None
        return cls(max(
            1,
            int(context.bundle.quantities.steady_copy_count()),
        ))

    def nest(self, program, phases):
        return phases.nested_pap(program)


class RapLoopShape(StandardPipelineShape):
    """ReuseAcrossPersistent: two-level persistent nest over static-bounded K.

    The outer ``resident`` loop refills the resident operand (A+MXSA for RAP=1,
    B+MXSB for RAP=2) on tile ``reuse=0`` and reuses it from registers on tiles
    ``reuse in [1, U)``.  Inside each tile, ``iter`` is statically unrolled into
    ``R = theta.rap_resident_ktiles`` sections with nested early exits ``T > k``
    and no K back-edge.
    """

    @classmethod
    def from_context(cls, context):
        theta = context.bundle.theta
        if not theta.reuse_across_persistent:
            return None
        return cls()

    def steady(self, program, phases):
        program = super().steady(program, phases)
        return phases.rap_prepare_last_section(program)

    def nest(self, program, phases):
        return phases.rap_pipeline(program)


_RAP_SHAPE_REGISTRATION = LoopShape.register(
    RapLoopShape,
    priority=250,
)
_NESTED_SHAPE_REGISTRATION = LoopShape.register(
    NestedPapShape,
    priority=200,
)
_PERSISTENT_SHAPE_REGISTRATION = LoopShape.register(
    PersistentLoopShape,
    priority=150,
)
_COPY_SHAPE_REGISTRATION = LoopShape.register(
    CopyLoopShape,
    priority=100,
)


class LoopSkeleton:
    """Own theta emission, shape selection, phase construction, and finalization."""

    def __init__(
        self,
        theta,
        quantities=None,
        emitter=None,
        operation_bundle=None,
    ):
        if operation_bundle is not None:
            if not isinstance(operation_bundle, ThetaOperationBundle):
                raise TypeError(
                    "operation_bundle must be a ThetaOperationBundle"
                )
            if emitter is not None or quantities is not None:
                raise TypeError(
                    "operation_bundle cannot be combined with emitter "
                    "or quantity overrides"
                )
            bundle = operation_bundle
        else:
            emitter = emitter or ThetaEmitter(theta, quantities)
            if not isinstance(emitter, ThetaEmitter):
                raise TypeError("emitter must be a ThetaEmitter")
            bundle = emitter.emit()
        self.operations = bundle
        self.phases = PhaseBuilder(bundle)
        self.profile_factory = ThetaProfileFactory(bundle)

    def build(self, *, verify=True) -> DecodedSchedule:
        """Build a schedule from theta through the selected shape plugin."""
        program = self.operations.seed_program()
        program = self.phases.place_and_retime(program)
        shape = LoopShape.find(self.phases)
        program = shape.construct(program, self.phases)
        program.shape = type(shape).__name__
        return self.profile_factory.finalize(program, verify=verify)


def decode_theta(theta, *, verify=True) -> DecodedSchedule:
    """Build a schedule, checking its Program unless the caller already did."""
    return LoopSkeleton(theta).build(verify=verify)
