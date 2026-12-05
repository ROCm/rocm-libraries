# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Prototype distributed planner over rocKE's normalized FusionGraph; CPU execution model."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

from .distributed_reduction import OrderedTree
from .fusion_ir import FusionGraph


class InvalidSpec(ValueError):
    """A logical contract contradicts its declared shapes, producers or participants."""


class Unavailable(RuntimeError):
    """No executable specialization or supplied reference for this configuration."""


class Tile(NamedTuple):
    tensor: str
    rank: int
    key: tuple  # immutable coordinates, e.g. (source token, top-k slot)


@dataclass(frozen=True)
class Local:
    """Derive (output tile, ordered input tiles, output bytes) from the local kernel footprint."""

    footprint: Callable
    uniform_input_bytes: int | None = None


@dataclass(frozen=True)
class Exchange:
    """AllGather uses every rank. AllToAllv routes each source to (destination, output key) pairs."""

    routes: dict | None = None


@dataclass(frozen=True)
class Reduction:
    """Pinned ordered expressions. fold_ranks certifies additional bit-equivalent executors."""

    expressions: dict
    owners: dict
    replicate: bool = True
    fold_ranks: frozenset | None = None


@dataclass(frozen=True)
class Machine:
    nodes: tuple
    local_start: float = 0
    local_per_byte: float = 1
    net_start: float = 0
    net_per_byte: float = 1
    local_enabled: bool = True
    net_enabled: bool = True


@dataclass(frozen=True)
class Step:
    op: str
    action: str
    output: Tile
    args: tuple
    size: int
    stage: int
    expression: object = None


@dataclass
class Plan:
    steps: list
    sinks: dict
    times: dict
    priority: tuple
    candidates: dict
    choice: str
    reason: str = ""
    reduction_strategy: str | None = None
    strategy_times: dict = field(default_factory=dict)

    @property
    def elapsed(self):
        return self.candidates[self.choice]

    def execute(self, inputs, kernels, reducers, reference=None):
        """Run CPU kernels or call the complete original program for a reference plan."""
        if self.choice == "reference":
            if reference is None:
                raise Unavailable(self.reason or "reference runner was not bound")
            return reference(inputs)
        values = {}

        for i in self.priority:
            n = self.steps[i]
            args = [values[j] for j in n.args]
            if n.action == "input":
                values[i] = inputs[n.output]
            elif n.action in ("move", "alias"):
                values[i] = args[0]
            elif n.action == "compute":
                values[i] = kernels[n.op](n.output, *args)
            else:
                values[i] = OrderedTree.parse(n.expression).evaluate(
                    args, reducers[n.op]
                )
        return {tile: values[i] for tile, i in self.sinks.items()}


def _reference(reason, score=None):
    return Plan([], {}, {}, (), {"reference": score}, "reference", reason)


def _pointwise(op, layouts):
    first, *others = op.inputs
    for tile in layouts[first]:
        reads = (tile, *(tile._replace(tensor=name) for name in others))
        yield tile._replace(tensor=op.outputs[0]), reads, None


_KERNEL_ATTR_KEYS = frozenset(
    {"kernel", "eps", "scale", "lo", "hi", "sharding_invariant"}
)


def _infer_contract(op, bindings):
    if (
        op.kind == "rocke_kernel"
        and "kernel" in op.attrs
        and set(op.attrs) <= _KERNEL_ATTR_KEYS
    ):
        rule = bindings.get(op.attrs["kernel"])
        return rule if isinstance(rule, Local) else None
    if op.kind == "all_gather" and not op.attrs:
        return Exchange()
    if op.kind == "all_to_allv" and set(op.attrs) == {"route_table"}:
        routes = bindings.get(op.attrs["route_table"])
        return Exchange(routes) if isinstance(routes, dict) else None
    if op.kind in ("all_reduce", "reduce_scatter") and set(op.attrs) == {
        "reduction_reference"
    }:
        rule = bindings.get(op.attrs["reduction_reference"])
        return (
            rule
            if isinstance(rule, Reduction)
            and rule.replicate == (op.kind == "all_reduce")
            else None
        )
    if op.kind == "pointwise_same_layout" and op.inputs and not op.attrs:
        return Local(_pointwise)
    return None


def compile_distributed(
    graph: FusionGraph,
    inputs,
    contracts,
    machine: Machine,
    *,
    duration=None,
    reference_time=None,
    only_candidate=None,
    bindings=None,
    reduction_strategy="auto",
):
    """Compile a pure single-communicator graph. Inputs map logical fragments to byte counts.

    The caller binds resolved shapes/routes for one invocation. Unknown semantics or a
    missing path keep the original invocation intact. Calibrations use common time units.
    """
    strategies = ("owner", "relay", "chain", "tree")
    if reduction_strategy not in ("auto", *strategies):
        raise ValueError(f"unknown reduction strategy {reduction_strategy!r}")
    policies = ("whole-stages", "all-tiles", "demand-fifo", "demand-critical")
    if only_candidate is not None and only_candidate not in (*policies, "reference"):
        raise ValueError(f"unknown schedule policy {only_candidate!r}")
    if only_candidate == "reference":
        return _reference("explicit full-reference control", reference_time)
    ranks = tuple(range(len(machine.nodes)))
    if not ranks:
        raise InvalidSpec("a communicator must contain a rank")
    costs = [
        machine.local_start,
        machine.local_per_byte,
        machine.net_start,
        machine.net_per_byte,
    ]
    if reference_time is not None:
        costs.append(reference_time)
    if not all(math.isfinite(x) and x >= 0 for x in costs):
        raise InvalidSpec("costs must be finite and nonnegative")
    if any(op.side_effects for op in graph.ops.values()):
        return _reference(
            "observable effects require the original invocation", reference_time
        )
    overrides = contracts or {}
    bindings = bindings or {}
    contracts = {
        op.name: overrides.get(op.name, _infer_contract(op, bindings))
        for op in graph.topological_ops()
    }
    for op in graph.topological_ops():
        if not isinstance(contracts.get(op.name), (Local, Exchange, Reduction)):
            return _reference(
                f"no certified tile footprint for {op.name}", reference_time
            )
        if len(op.outputs) != 1:
            return _reference(
                "multi-result operation requires the reference runner", reference_time
            )
    has_reductions = any(isinstance(rule, Reduction) for rule in contracts.values())
    if reduction_strategy != "auto":
        strategies = (reduction_strategy,)
    elif not has_reductions or len(set(machine.nodes)) == 1:
        strategies = ("owner",)
    elif not any(
        isinstance(rule, Reduction) and rule.fold_ranks for rule in contracts.values()
    ):
        strategies = ("owner", "relay")

    # Each candidate sees the same finite, invocation-bound route table and local read sets.
    if len(strategies) > 1:
        contracts = {
            name: (
                Exchange({t: tuple(rows) for t, rows in rule.routes.items()})
                if isinstance(rule, Exchange) and rule.routes is not None
                else rule
            )
            for name, rule in contracts.items()
        }
    footprints = {}
    best, strategy_times = None, {}

    def preference(plan):
        fallback = only_candidate is not None and plan.choice == "reference"
        score = math.inf if plan.elapsed is None else plan.elapsed
        return (fallback or plan.elapsed is None, score, plan.choice != "reference")

    for strategy in strategies:
        plan = _compile_strategy(
            graph,
            inputs,
            contracts,
            machine,
            ranks,
            duration,
            reference_time,
            only_candidate,
            strategy,
            footprints,
        )
        if has_reductions:
            plan.reduction_strategy = strategy if plan.choice != "reference" else None
            strategy_times[strategy] = min(
                (s for policy, s in plan.candidates.items() if policy != "reference"),
                default=None,
            )
        if best is None or preference(plan) < preference(best):
            best = plan
    best.strategy_times = strategy_times
    return best


def _compile_strategy(
    graph,
    inputs,
    contracts,
    machine,
    ranks,
    duration,
    reference_time,
    only_candidate,
    strategy,
    footprints,
):
    steps, index, locations, delivered = [], {}, {}, {}
    node_number = {node: i for i, node in enumerate(dict.fromkeys(machine.nodes))}
    sites = tuple(node_number[node] for node in machine.nodes)
    members = [[] for _ in node_number]
    lanes = []
    for rank, site in enumerate(sites):
        lanes.append(len(members[site]))
        members[site].append(rank)

    def add(op, action, tile, args, size, stage, expression=None):
        if (
            type(tile.rank) is not int
            or tile.rank not in ranks
            or type(size) is not int
            or size < 0
        ):
            raise InvalidSpec(f"invalid rank or byte count for {tile}")
        i = len(steps)
        steps.append(Step(op, action, tile, tuple(args), size, stage, expression))
        return i

    def bind(op, action, tile, args, size, stage, expression=None):
        if tile in index:
            raise InvalidSpec(f"overlapping output coordinates {tile}")
        index[tile] = add(op, action, tile, args, size, stage, expression)
        locations.setdefault(tile.tensor, []).append(tile)
        return index[tile]

    def at(i, dst, stage):
        src = steps[i]
        if src.output.rank == dst:
            return i
        key = (i, dst)
        if key not in delivered:
            delivered[key] = add(
                src.op, "move", src.output._replace(rank=dst), (i,), src.size, stage
            )
        return delivered[key]

    defined = set(graph.inputs)
    for tile, size in inputs.items():
        if tile.tensor not in defined:
            raise InvalidSpec(f"unexpected graph input {tile.tensor}")
        bind("", "input", tile, (), size, -1)
    for stage, op in enumerate(graph.topological_ops()):
        if not set(op.inputs) <= defined or op.outputs[0] in defined:
            raise InvalidSpec(f"{op.name} does not follow SSA definitions")
        out = op.outputs[0]
        rule = contracts[op.name]
        tiles = {name: tuple(locations.get(name, ())) for name in op.inputs}
        if isinstance(rule, Local):
            if rule.uniform_input_bytes is not None and any(
                steps[index[t]].size != rule.uniform_input_bytes
                for layout in tiles.values()
                for t in layout
            ):
                return _reference(
                    "input tile size differs from the kernel layout binding",
                    reference_time,
                )
            if op.name not in footprints:
                try:
                    footprints[op.name] = [
                        (target, tuple(reads), size)
                        for target, reads, size in rule.footprint(op, tiles)
                    ]
                except Unavailable as error:
                    return _reference(str(error), reference_time)
            for target, reads, size in footprints[op.name]:
                if target.tensor != out or any(
                    t.tensor not in tiles or t not in index for t in reads
                ):
                    raise InvalidSpec(
                        f"{op.name} reads or writes outside its declared values"
                    )
                args = [at(index[t], target.rank, stage) for t in reads]
                if size is None:
                    if not args:
                        raise InvalidSpec(
                            "a source-free kernel must state its output size"
                        )
                    size = steps[args[0]].size
                bind(op.name, "compute", target, args, size, stage)
        elif len(op.inputs) != 1:
            raise InvalidSpec(f"{op.name} expects one input tensor")
        elif isinstance(rule, Exchange):
            sources = tiles[op.inputs[0]]
            if rule.routes is not None and set(rule.routes) != set(sources):
                raise InvalidSpec(
                    "route counts must describe every source, including empty routes"
                )
            for src in sources:
                targets = (
                    ((r, (src.rank, *src.key)) for r in ranks)
                    if rule.routes is None
                    else rule.routes[src]
                )
                for dst, key in targets:
                    arg = at(index[src], dst, stage)
                    bind(
                        op.name,
                        "alias",
                        Tile(out, dst, key),
                        (arg,),
                        steps[arg].size,
                        stage,
                    )
        else:
            if rule.fold_ranks is not None and any(
                type(r) is not int or r not in ranks for r in rule.fold_ranks
            ):
                raise InvalidSpec(
                    "a certified reduction executor is outside the communicator"
                )
            groups = {}
            for src in tiles[op.inputs[0]]:
                groups.setdefault(src.key, {})[src.rank] = index[src]
            if set(groups) != set(rule.expressions) or set(groups) != set(rule.owners):
                return _reference(
                    "the reference descriptor does not cover every reduction interval",
                    reference_time,
                )
            for key, sources in groups.items():
                if set(sources) != set(ranks):
                    return _reference(
                        "reduction tiles need interval reconciliation", reference_time
                    )
                owner, expr = rule.owners[key], rule.expressions[key]
                try:
                    tree = OrderedTree.parse(expr)
                    complete = sorted(
                        r for r in tree.vertices if isinstance(r, int)
                    ) == list(ranks)
                except ValueError:
                    complete = False
                if not complete or type(owner) is not int or owner not in ranks:
                    return _reference(
                        "invalid reduction certificate for the interval", reference_time
                    )
                sizes = {steps[i].size for i in sources.values()}
                if len(sizes) != 1:
                    return _reference(
                        "reduction byte extents need interval reconciliation",
                        reference_time,
                    )
                size = sizes.pop()
                if strategy in ("chain", "tree"):
                    allowed = {owner, *(rule.fold_ranks or ())}
                    executors = [[r for r in team if r in allowed] for team in members]
                    eligible = {v for v, team in enumerate(executors) if team}
                    if strategy == "tree":
                        assignment = tree.place(sites, eligible, owner, rule.replicate)
                    else:
                        assignment = tree.chain_sites(sites, eligible)
                        if assignment is None:
                            return _reference(
                                "accumulator chain needs a legal site at each new leaf",
                                reference_time,
                            )
                    values = {
                        i: sources[r]
                        for i, r in enumerate(tree.vertices)
                        if isinstance(r, int)
                    }
                    for i, v, operands, arithmetic in tree.workers(assignment):
                        team = executors[v]
                        rank = (
                            owner
                            if v == sites[owner]
                            else team[lanes[owner] % len(team)]
                        )
                        args = [at(values[j], rank, stage) for j in operands]
                        values[i] = add(
                            op.name,
                            "fold",
                            Tile(out, rank, key),
                            args,
                            size,
                            stage,
                            arithmetic,
                        )
                    root = values[len(tree.vertices) - 1]
                else:
                    args = [at(sources[r], owner, stage) for r in ranks]
                    root = bind(
                        op.name, "fold", Tile(out, owner, key), args, size, stage, expr
                    )

                root_site = sites[steps[root].output.rank]
                destinations = [owner]
                if rule.replicate:
                    destinations.extend(r for r in ranks if r != owner)
                for dst in destinations:
                    if dst == owner and strategy in ("owner", "relay"):
                        continue
                    src, v = root, sites[dst]
                    if strategy != "owner" and rule.replicate and v != root_site:
                        gateway = members[v][lanes[owner] % len(members[v])]
                        src = at(root, gateway, stage)
                    arg = at(src, dst, stage)
                    bind(op.name, "alias", Tile(out, dst, key), (arg,), size, stage)
        defined.add(out)
    if not set(graph.outputs) <= defined:
        raise InvalidSpec("graph output has no logical producer")
    sinks = {t: i for t, i in index.items() if t.tensor in graph.outputs}
    live = set(sinks.values())
    for i in reversed(range(len(steps))):
        if i in live:
            live.update(steps[i].args)

    def task(i):
        n = steps[i]
        rank = n.output.rank
        if n.action in ("input", "alias"):
            return 0, ()
        if n.action == "move":
            src = steps[n.args[0]].output.rank
            a, b = machine.nodes[src], machine.nodes[rank]
            resources = (("send", src), ("recv", rank))
            if a == b:
                if not machine.local_enabled:
                    raise Unavailable("local peer path unavailable")
                return machine.local_start + machine.local_per_byte * n.size, resources
            if not machine.net_enabled:
                raise Unavailable("network path unavailable")
            return (
                machine.net_start + machine.net_per_byte * n.size,
                (*resources, ("nic_out", a), ("nic_in", b)),
            )
        cost = duration(n) if duration is not None else 1
        if not math.isfinite(cost) or cost < 0:
            raise InvalidSpec(f"invalid calibrated duration for {n.op}")
        return cost, (("cu", rank),)

    scores, schedules = {}, {}
    for name, nodes, fenced, critical in (
        ("whole-stages", set(range(len(steps))), True, False),
        ("all-tiles", set(range(len(steps))), False, True),
        ("demand-fifo", live, False, False),
        ("demand-critical", live, False, True),
    ):
        if only_candidate is not None and only_candidate != name:
            continue
        try:
            costs = {i: task(i) for i in nodes}
        except Unavailable:
            continue
        times, order = _schedule(steps, costs, fenced, critical)
        scores[name] = max((end for _, end in times.values()), default=0)
        schedules[name] = times, order
    if reference_time is not None and only_candidate is None:
        scores["reference"] = reference_time
    if not schedules:
        return _reference("no enabled transport for a live remote read", reference_time)
    # Prefer smaller live graphs on ties. A calibrated reference wins a tie.
    tie = ("reference", "demand-critical", "demand-fifo", "all-tiles", "whole-stages")
    best = min(scores, key=lambda name: (scores[name], tie.index(name)))
    times, order = schedules.get(best, ({}, ()))
    return Plan(steps, sinks, times, order, scores, best)


def _schedule(steps, costs, fenced, critical):
    """Earliest feasible list schedule with exclusive resources, preserving ordered data edges."""
    users = {i: [] for i in costs}
    for i in costs:
        for parent in set(steps[i].args):
            users[parent].append(i)
    tail = {}
    for i in sorted(costs, reverse=True):
        tail[i] = costs[i][0] + max((tail[j] for j in users[i]), default=0)
    available, times, order = {}, {}, []
    groups = {}
    for i in sorted(costs):
        groups.setdefault(steps[i].stage if fenced else 0, set()).add(i)
    floor = 0
    for group in groups.values():
        while group:
            choices = []
            for i in group:
                deps = steps[i].args
                if not all(j in times for j in deps):
                    continue
                _, resources = costs[i]
                start = max(
                    [floor]
                    + [times[j][1] for j in deps]
                    + [available.get(k, 0) for k in resources]
                )
                choices.append((start, -tail[i] if critical else 0, i))
            if not choices:
                raise InvalidSpec("cyclic event dependencies")
            start, _, i = min(choices)
            length, resources = costs[i]
            times[i] = (start, start + length)
            order.append(i)
            for k in resources:
                available[k] = start + length
            group.remove(i)
        if fenced:
            floor = max((t[1] for t in times.values()), default=0)
    return times, tuple(order)
