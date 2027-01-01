# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Structural LoopIR-to-GIR CFG patterns.

Patterns own CFG topology.  Operation projection remains in
``loopir_to_gir``; edge meaning is projected from the authored
``Cond``/``Loop``/``Let`` structure into the canonical GIR edge model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace as _dc_replace
import itertools

from ..LoopModel.loopir import (
    DRAIN,
    PROLOGUE,
    SHORT,
    STEADY,
    TENSOR_LOAD,
    Cond,
    Let,
    Loop,
    Movement,
    Program,
    Region,
    walk,
)
from .loopir_to_gir import (
    BlockBinding as _BlockBinding,
    CfgBuilder,
    allocate_gens as _allocate_gens,
    bind_block as _bind_block,
)
from .gir.cfg_edit import CfgEdit
from .gir.nodes import (
    AbsolutePhase,
    Block,
    BlockRole,
    BlockRoleKind,
    Bound,
    CondChain,
    CondGoto,
    EXIT,
    Goto,
    Mark,
    Mma,
    Move,
    Pred,
    RelativePhase,
    Return,
    Trips,
    blocks_for_role,
    copy_unit,
    counted_back_edge,
    descriptor_unit,
    terminator_targets,
)


def _marked_segments(body):
    result = {}
    current = None
    nodes = []
    for node in body:
        if isinstance(node, Region):
            if current is not None:
                result[current] = tuple(nodes)
            current = node.tag
            nodes = []
        else:
            nodes.append(node)
    if current is not None:
        result[current] = tuple(nodes)
    return result


@dataclass(frozen=True)
class PipelineParts:
    guard: object
    regions: dict
    short_regions: dict


def _pipeline_parts(program):
    body = program.body
    if len(body) == 1 and isinstance(body[0], Cond):
        guard = body[0]
        regions = _marked_segments(guard.then_body)
        short = _marked_segments(guard.else_body)
    else:
        guard = None
        regions = _marked_segments(body)
        short = {}
    if not {PROLOGUE, STEADY} <= set(regions):
        return None
    return PipelineParts(guard, regions, short)


def _nested_parts(body):
    for node in body:
        if not isinstance(node, Cond):
            continue
        regions = _marked_segments(node.then_body)
        short = _marked_segments(node.else_body)
        if {PROLOGUE, STEADY, DRAIN} <= set(regions):
            return PipelineParts(node, regions, short)
    regions = _marked_segments(body)
    if {PROLOGUE, STEADY} <= set(regions):
        return PipelineParts(None, regions, {})
    return None


def _region_bodies(program):
    regions = []
    current_tag = None
    current = []
    for node in program.body:
        if isinstance(node, Region):
            if current_tag is not None:
                regions.append((current_tag, tuple(current)))
            current_tag = node.tag
            current = []
        else:
            current.append(node)
    if current_tag is None:
        return (("entry", tuple(current)),)
    regions.append((current_tag, tuple(current)))
    return tuple(regions)


def _role(tag, index=0, count=1):
    if tag is PROLOGUE:
        return BlockRole.prologue()
    if tag is STEADY:
        return BlockRole.steady_copy(index, count)
    if tag is DRAIN:
        return BlockRole.drain(index)
    if tag is SHORT:
        return BlockRole.short(index)
    return BlockRole(BlockRoleKind.OTHER)


def _constant_value(expression):
    """A LoopIR expression evaluated with every free parameter at zero.

    Phase differences between two bodies of one pipeline are parameter
    independent, so this is exact for them; it is how a ``Let``-bound axis
    value becomes the integer an edge carries.
    """
    value = expression.evaluate(
        {parameter: 0 for parameter in expression.free_params()}
    )
    if not isinstance(value, int):
        raise RuntimeError(
            f"non-integral LoopIR phase value: {expression.render()}"
        )
    return int(value)


_PATTERN_REGISTRY = []
_REGISTRATION_ORDER = itertools.count()


class CfgPattern(ABC):
    """Priority-ordered structural pattern with a separate linear fallback.

    ``match`` is given the lowering ``profile`` as well as the LoopIR fragment, because the
    topology a fragment needs is not always a property of the fragment: whether a tail loop runs
    past the modelled region is a target fact, and it decides whether the CFG has a step after
    the drain chain.  LoopIR stays free of it.
    """

    @abstractmethod
    def match(self, fragment, profile=None) -> bool:
        ...

    @abstractmethod
    def emit(self, fragment, profile, *, include_dependencies=True):
        ...

    @classmethod
    def register(cls, pattern_cls=None, *, priority=0):
        def install(registered):
            token = object()
            _PATTERN_REGISTRY.append(
                (-int(priority), next(_REGISTRATION_ORDER), token, registered())
            )
            registered._cfg_pattern_token = token
            return registered

        return install if pattern_cls is None else install(pattern_cls)

    @classmethod
    def unregister(cls, token):
        before = len(_PATTERN_REGISTRY)
        _PATTERN_REGISTRY[:] = [
            item for item in _PATTERN_REGISTRY if item[2] is not token
        ]
        if len(_PATTERN_REGISTRY) == before:
            raise KeyError("unknown CfgPattern registration")

    @staticmethod
    def match_root(fragment, profile=None):
        for _priority, _order, _token, pattern in sorted(_PATTERN_REGISTRY):
            if pattern.match(fragment, profile):
                return pattern
        return LinearPhase()


def _projection_inputs(program, profile, include_dependencies, enclosing=None):
    from .loopir_to_gir import (
        _dependency_map,
        _read_issue_axes,
    )

    deps = (
        _dependency_map(enclosing or program, profile)
        if include_dependencies else {}
    )
    issue_axes, source_issue_axes = _read_issue_axes(program, profile)
    environment = {
        key: 0
        for axis, _scope in program.agents
        for key in (axis, axis.name)
    }
    return deps, issue_axes, source_issue_axes, environment


def _convert_body(
    body,
    gens,
    deps,
    environment,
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
    from .loopir_to_gir import _convert_body as convert

    return convert(
        body,
        gens,
        deps,
        environment,
        source_delta=source_delta,
        destination_delta=destination_delta,
        absolute=absolute,
        profile=profile,
        carried=carried,
        before_loop=before_loop,
        issue_axes=issue_axes,
        source_issue_axes=source_issue_axes,
    )


def _parameter_minus_constant(expression):
    from .loopir_to_gir import _parameter_minus_constant as split

    return split(expression)


def _explicit_pipeline_depth(program):
    from .loopir_to_gir import _explicit_pipeline_depth as derive

    return derive(program)


def _steady_copies(loop):
    """The steady body's copy Lets, recognized by structure, not by axis name.

    A copy ring is the whole steady body: at least two ``Let``s of one axis
    that is not the loop axis itself, whatever that axis is named.
    """

    if len(loop.body) < 2 or any(
        not isinstance(node, Let) for node in loop.body
    ):
        return None
    names = {step.axis.name for step in loop.body}
    if names == {loop.axis.name}:
        return None
    if len(names) != 1:
        raise RuntimeError("steady copy Lets must bind one axis")
    return loop.body


def _steady_entrance(guard, loop):
    """The branch into steady, projected from the authored pipeline ``Cond``.

    That ``Cond`` admits the whole pipeline when its trip test is true
    (``lhs >= peel``).  Equality has an empty steady and falls through to
    drain, so the taken edge is the same comparison made strict
    (``lhs > peel``).  A pipeline with no ``Cond`` uses the steady
    ``Loop``'s own ``hi - lo > 0``, which is that same test.
    """

    projected = _entrance_from_cond(guard)
    if projected is not None:
        return projected
    variable, sub = _parameter_minus_constant(loop.hi - loop.lo)
    if not variable:
        raise RuntimeError("a steady entrance needs a runtime trip count")
    return Pred(variable, ">", Bound(const=int(sub)))


def _entrance_from_cond(guard):
    pred = getattr(guard, "pred", None)
    if getattr(pred, "op", None) != ">=":
        return None
    rhs = getattr(pred, "rhs", None)
    constant = getattr(rhs, "constant_value", None)
    if constant is None:
        return None
    variable, sub = _parameter_minus_constant(pred.lhs)
    if not variable:
        return None
    return Pred(variable, ">", Bound(const=int(sub) + int(constant)))


@CfgPattern.register(priority=100)
class PipelinePhases(CfgPattern):
    """Standard PROLOGUE/STEADY/DRAIN/SHORT topology."""

    def match(self, fragment, profile=None):
        return _pipeline_parts(fragment) is not None

    def emit(self, fragment, profile, *, include_dependencies=True, enclosing=None):
        """``enclosing`` is the program whose outer loop repeats ``fragment``, if any."""
        parts = _pipeline_parts(fragment)
        if parts is None:
            raise RuntimeError("PipelinePhases requires pipeline Regions")
        return self._emit_parts(
            fragment,
            parts,
            profile,
            include_dependencies,
            enclosing,
        )

    def _emit_parts(self, program, parts, profile, include_dependencies, enclosing=None):
        regions = parts.regions
        has_drain = DRAIN in regions
        gens = _allocate_gens(program, profile)
        builder = CfgBuilder(gens)
        builder.program.entry = "prologue"
        deps, issue_axes, source_issue_axes, agent_environment = (
            _projection_inputs(program, profile, include_dependencies, enclosing)
        )
        # The first tile's prologue has nothing before it; a later tile's follows the last
        # reads of the tile before, so it keeps the dependences on them.
        first_in_program = enclosing is None

        prologue, _ = _convert_body(
            regions[PROLOGUE],
            gens,
            deps,
            agent_environment,
            absolute=True,
            profile=profile,
            before_loop=first_in_program,
            issue_axes=issue_axes,
            source_issue_axes=source_issue_axes,
        )
        steady_loops = [
            node for node in regions[STEADY] if isinstance(node, Loop)
        ]
        if len(steady_loops) != 1:
            raise RuntimeError("steady region requires one runtime Loop")
        steady_loop = steady_loops[0]
        copy_steps = _steady_copies(steady_loop)
        if copy_steps:
            if len(copy_steps) != len(steady_loop.body):
                raise RuntimeError(
                    "materialized steady copies must cover the whole steady body"
                )
            copy_axis = copy_steps[0].axis
            steady_variants = tuple(step.body for step in copy_steps)
            copy_bindings = tuple(
                {copy_axis: step.value.evaluate({})}
                for step in copy_steps
            )
        else:
            copy_axis = steady_loop.axis
            steady_variants = (steady_loop.body,)
            copy_bindings = ({},)
        copy_count = len(steady_variants)
        nested = _nested_parts(steady_variants[0])

        def convert_steady(index):
            environment = {
                **agent_environment,
                steady_loop.axis: index,
                **copy_bindings[index],
            }
            body = steady_variants[index]
            nested_here = _nested_parts(body)
            if nested_here is None:
                converted, symbolic = _convert_body(
                    body,
                    gens,
                    deps,
                    environment,
                    source_delta=0,
                    destination_delta=0,
                    profile=profile,
                    carried=True,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                if symbolic:
                    raise RuntimeError(
                        "steady body contains a second symbolic Loop"
                    )
                return converted
            nested_steady = next(
                node
                for node in nested_here.regions[STEADY]
                if isinstance(node, Loop)
            )
            remainder_nodes = tuple(
                node for node in body if node is not nested_here.guard
            )
            core, _ = _convert_body(
                (
                    nested_steady,
                    *nested_here.regions[DRAIN],
                ),
                gens,
                deps,
                environment,
                source_delta=0,
                destination_delta=0,
                profile=profile,
                carried=True,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            next_prefetch, _ = _convert_body(
                nested_here.regions[PROLOGUE],
                gens,
                deps,
                {**environment, steady_loop.axis: index + 1},
                source_delta=1,
                destination_delta=1,
                profile=profile,
                carried=True,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            remainder, symbolic = _convert_body(
                remainder_nodes,
                gens,
                deps,
                environment,
                source_delta=0,
                destination_delta=0,
                profile=profile,
                carried=True,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            if symbolic:
                raise RuntimeError(
                    "steady remainder contains a symbolic Loop"
                )
            return core + next_prefetch + remainder

        steady_bodies = [
            convert_steady(index) for index in range(copy_count)
        ]
        if nested is not None:
            initial, _ = _convert_body(
                nested.regions[PROLOGUE],
                gens,
                deps,
                {
                    **agent_environment,
                    steady_loop.axis: 0,
                    **copy_bindings[0],
                },
                absolute=True,
                profile=profile,
                before_loop=first_in_program,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            prologue += initial

        variable, sub = _parameter_minus_constant(
            steady_loop.hi - steady_loop.lo
        )
        drain_steps = tuple(
            node
            for node in regions.get(DRAIN, ())
            if isinstance(node, Let)
        )
        drain_bodies = []
        for index, step in enumerate(drain_steps):
            register_phase = index + 1 if copy_count > 1 else 0
            if nested is None:
                converted, _ = _convert_body(
                    step.body,
                    gens,
                    deps,
                    {**agent_environment, step.axis: register_phase},
                    source_delta=0,
                    destination_delta=0,
                    profile=profile,
                    carried=True,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
            else:
                nested_step = _nested_parts(step.body)
                if nested_step is None:
                    raise RuntimeError(
                        "drain lost the nested LoopIR pipeline"
                    )
                nested_steady = next(
                    node
                    for node in nested_step.regions[STEADY]
                    if isinstance(node, Loop)
                )
                core, _ = _convert_body(
                    (
                        nested_steady,
                        *nested_step.regions[DRAIN],
                    ),
                    gens,
                    deps,
                    {**agent_environment, step.axis: register_phase},
                    source_delta=0,
                    profile=profile,
                    carried=True,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                next_prefetch = []
                if index + 1 < len(drain_steps):
                    next_prefetch, _ = _convert_body(
                        nested_step.regions[PROLOGUE],
                        gens,
                        deps,
                        {**agent_environment, step.axis: register_phase},
                        source_delta=1,
                        profile=profile,
                        carried=True,
                        issue_axes=issue_axes,
                        source_issue_axes=source_issue_axes,
                    )
                remainder, _ = _convert_body(
                    tuple(
                        node
                        for node in step.body
                        if node is not nested_step.guard
                    ),
                    gens,
                    deps,
                    {**agent_environment, step.axis: register_phase},
                    source_delta=0,
                    profile=profile,
                    carried=True,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                converted = core + next_prefetch + remainder
            drain_bodies.append(converted)
        if has_drain and not drain_bodies:
            drain_bodies = [[]]

        short_bodies = []
        short_body = parts.short_regions.get(SHORT, ())
        short_loops = [
            node for node in short_body if isinstance(node, Loop)
        ]
        if short_loops:
            for index in range(len(drain_bodies)):
                converted, _ = _convert_body(
                    short_loops[0].body,
                    gens,
                    deps,
                    {
                        **agent_environment,
                        short_loops[0].axis: index,
                    },
                    absolute=True,
                    profile=profile,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                short_bodies.append(converted)

        drain_labels = [
            f"drain{index}" for index in range(len(drain_bodies))
        ]
        short_labels = [
            f"short{index}" for index in range(len(short_bodies))
        ]
        steady_labels = [
            "steady",
            *(
                f"steady{index}"
                for index in range(1, copy_count)
            ),
        ]
        exit_target = drain_labels[0] if drain_labels else "end"
        false_target = short_labels[0] if short_labels else exit_target
        peel_depth = (
            len(drain_bodies)
            if has_drain
            else _explicit_pipeline_depth(program)
        )
        if parts.guard is None:
            prologue_term = Goto(
                steady_labels[0] if variable else false_target
            )
        elif variable:
            prologue_term = CondGoto(
                _steady_entrance(parts.guard, steady_loop),
                steady_labels[0],
                false_target,
            )
        else:
            prologue_term = Goto(false_target)
        # Each block is stated with the LoopIR binding its body was lowered
        # under; every edge between them is derived in ``builder.finish()``.
        builder.add(
            Block(
                phase="prologue",
                block_role=BlockRole.prologue(peel_depth),
                body=[
                    Mark("phase_boundary", {"phase": "prologue"}),
                    *prologue,
                ],
                term=prologue_term,
            ),
            _BlockBinding(
                absolute=True,
                handoff=_constant_value(steady_loop.lo),
            ),
        )

        for index, (label, body) in enumerate(
            zip(steady_labels, steady_bodies)
        ):
            last = index == copy_count - 1
            term = counted_back_edge(
                Trips(variable, sub),
                steady_labels[0] if last else steady_labels[index + 1],
                exit_target,
            )
            builder.add(
                Block(
                    phase=label,
                    block_role=BlockRole.steady_copy(index, copy_count),
                    body=[
                        Mark("phase_boundary", {"phase": label}),
                        *body,
                    ],
                    term=term,
                ),
                _BlockBinding(
                    axis=copy_axis,
                    value=copy_bindings[index].get(copy_axis, 0),
                    # What LEAVING this copy owes the loop axis: the copies spent getting here.
                    # The last one owes the whole trip, which is the count -- the same number its
                    # position gives it, so the latch keeps the span it always had.
                    loop_axis=steady_loop.axis,
                    span=index + 1,
                ),
            )

        for index, (label, body) in enumerate(
            zip(drain_labels, drain_bodies)
        ):
            target = (
                drain_labels[index + 1]
                if index + 1 < len(drain_labels)
                else "end"
            )
            step = drain_steps[index] if index < len(drain_steps) else None
            builder.add(
                Block(
                    phase=label,
                    block_role=BlockRole.drain(index),
                    body=[
                        Mark("phase_boundary", {"phase": label}),
                        *body,
                    ],
                    term=Goto(target),
                ),
                _BlockBinding()
                if step is None
                else _BlockBinding(
                    axis=step.axis,
                    value=_constant_value(step.value),
                ),
            )

        for index, (label, body) in enumerate(
            zip(short_labels, short_bodies)
        ):
            target = (
                short_labels[index + 1]
                if index + 1 < len(short_labels)
                else "end"
            )
            builder.add(
                Block(
                    phase=label,
                    block_role=BlockRole.short(index),
                    body=[
                        Mark("phase_boundary", {"phase": label}),
                        *body,
                    ],
                    term=Goto(target),
                    model_only=True,
                ),
                # A SHORT body is the Loop body at a fixed trip: it ends one
                # chunk past the trip it was lowered at.
                _BlockBinding(absolute=True, handoff=index + 1),
            )

        gir = builder.finish()
        if profile is not None:
            gir.meta.update(profile.as_meta())
        return gir


@CfgPattern.register(priority=450)
class NestedPipeline(PipelinePhases):
    """Pipeline with an inner structural pipeline inside steady (PAP).

    For ``NestedPapShape`` (an enclosing persistent loop pipelined by one chunk
    across trips), lowers the inner pipeline as its own CFG and wraps it with::

        persist_guard -> pap_cold_load -> tile_setup -> prologue -> ...
          -> pap_guard -> pap_prefetch -> drain_last -> tile_close -> tile_setup | end

    Unlike :class:`PersistentPipeline`, the outer back-edge carries the LDS
    generation forward by ``+1`` rather than resetting to 0, matching PAP's
    bank-preserving handoff into the next tile.
    """

    def match(self, fragment, profile=None):
        parts = _pipeline_parts(fragment)
        if parts is None:
            return False
        steady = [
            node
            for node in parts.regions.get(STEADY, ())
            if isinstance(node, Loop)
        ]
        return bool(steady and _nested_parts(steady[0].body))

    @staticmethod
    def _tensor_loads(nodes):
        return tuple(
            node for node in walk(nodes)
            if isinstance(node, Movement) and node.op is TENSOR_LOAD
        )

    @staticmethod
    def _pap_loads(outer_loop):
        inner = _nested_parts(outer_loop.body)
        if inner is None:
            return ()
        if DRAIN in inner.regions:
            lets = [n for n in inner.regions[DRAIN] if isinstance(n, Let)]
            if not lets:
                return ()
            return NestedPipeline._tensor_loads(lets[-1].body)
        return tuple(
            n for n in inner.regions.get(STEADY, ())
            if isinstance(n, Movement) and n.op is TENSOR_LOAD
        )

    @staticmethod
    def _gen_for_ref(ref, gens):
        operand = str(ref.tile.operand)
        if (operand, 0) in gens:
            return gens[(operand, 0)]
        for (op_name, _region), gen in gens.items():
            if op_name == operand:
                return gen
        return None

    @classmethod
    def _relativize_move(cls, inst, gens, *, dst_delta=None):
        if not isinstance(inst, Move):
            return inst

        def rewrite_ref(ref, override):
            if ref.tile.space != "shared":
                return ref
            gen = cls._gen_for_ref(ref, gens)
            if gen is None:
                return ref
            if override is not None:
                return _dc_replace(ref, phase=RelativePhase(gen, int(override)))
            if isinstance(ref.phase, AbsolutePhase):
                return _dc_replace(ref, phase=RelativePhase(gen, int(ref.phase.value)))
            return ref

        return _dc_replace(
            inst,
            srcs=tuple(rewrite_ref(r, None) for r in inst.srcs),
            dsts=tuple(rewrite_ref(r, dst_delta) for r in inst.dsts),
        )

    def emit(self, fragment, profile, *, include_dependencies=True, enclosing=None):
        parts = _pipeline_parts(fragment)
        if parts is None:
            raise RuntimeError("NestedPipeline requires outer pipeline Regions")
        cold_loads = self._tensor_loads(parts.regions.get(PROLOGUE, ()))
        outer_loop = next(
            node for node in parts.regions[STEADY] if isinstance(node, Loop)
        )
        outer_drain = next(
            (node for node in parts.regions.get(DRAIN, ()) if isinstance(node, Let)),
            None,
        )
        if not cold_loads or outer_drain is None:
            return super().emit(
                fragment,
                profile,
                include_dependencies=include_dependencies,
                enclosing=enclosing,
            )

        pap_loads = self._pap_loads(outer_loop)
        tile = Program(
            fragment.params,
            fragment.axes,
            fragment.operands,
            outer_drain.body,
            fragment.agents,
        )
        gir = CfgPattern.match_root(tile, profile).emit(
            tile,
            profile,
            include_dependencies=include_dependencies,
            enclosing=fragment,
        )

        # Every prologue shared access rotates with the tile-entry LDS bank
        # rather than pinning to physical bank 0.
        prologue_label = gir.entry
        prologue_blk = gir.blocks[prologue_label]
        prologue_blk.body = [
            self._relativize_move(inst, gir.gens)
            for inst in prologue_blk.body
        ]
        if not any(isinstance(inst, (Move, Mma)) for inst in prologue_blk.body):
            prologue_blk.body.append(Mark("guard_anchor", {}))

        deps, issue_axes, source_issue_axes, env = _projection_inputs(
            tile, profile, include_dependencies, enclosing=fragment
        )
        cold_moves, _ = _convert_body(
            cold_loads,
            gir.gens,
            deps,
            env,
            profile=profile,
            carried=True,
            before_loop=True,
            issue_axes=issue_axes,
            source_issue_axes=source_issue_axes,
        )
        cold_moves = [
            self._relativize_move(inst, gir.gens, dst_delta=0)
            for inst in cold_moves
        ]
        pap_moves = []
        if pap_loads:
            raw_pap, _ = _convert_body(
                pap_loads,
                gir.gens,
                deps,
                env,
                profile=profile,
                carried=True,
                before_loop=False,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            pap_moves = [
                _dc_replace(
                    self._relativize_move(inst, gir.gens, dst_delta=1),
                    next_tile=True,
                )
                for inst in raw_pap
            ]

        variable, sub = _parameter_minus_constant(outer_loop.hi - outer_loop.lo)
        entry_sub = max(0, int(sub) - 1)
        drains = blocks_for_role(gir, BlockRoleKind.DRAIN)

        # Units initialized to their cold-load chunk / bank at tile_setup so both
        # cold and primed tiles share the same post-first-load gr_increment and swap.
        setup_pins = []
        seen_gr, seen_swap = set(), set()
        for inst in cold_moves:
            members, refs = copy_unit(inst)
            if members is None or not refs:
                continue
            phase = refs[0].phase
            cold_gen = (
                int(phase.delta)
                if isinstance(phase, RelativePhase)
                else int(phase.value)
                if isinstance(phase, AbsolutePhase)
                else 0
            )
            unit = tuple(members)
            if unit not in seen_gr:
                seen_gr.add(unit)
                setup_pins.append(Mark("chunk_pin", {"unit": unit, "chunk": cold_gen}))
            desc = descriptor_unit(gir, members)
            if desc not in seen_swap:
                seen_swap.add(desc)
                setup_pins.append(
                    Mark("buffer_pin", {"hop": "tensor_load", "unit": desc, "gen": cold_gen})
                )

        with CfgEdit(gir) as cfg:
            if pap_moves and drains:
                drain_last = drains[-1].label
                pap_prefetch = cfg.add_block(
                    "pap_prefetch",
                    body=list(pap_moves),
                    term=Goto(drain_last),
                    block_role=BlockRole.pap_prefetch(),
                )
                pap_guard = cfg.add_block(
                    "pap_guard",
                    body=[
                        Mark("phase_boundary", {"phase": "pap_guard"}),
                        Mark("guard_anchor", {}),
                    ],
                    term=CondGoto(
                        Pred(variable, ">", Bound(const=int(sub))),
                        pap_prefetch.label,
                        drain_last,
                    ),
                    block_role=BlockRole.pap_guard(),
                )
                for label in [
                    label for label, block in gir.blocks.items()
                    if label not in (pap_guard.label, pap_prefetch.label)
                    and drain_last in terminator_targets(block.term)
                ]:
                    cfg.retarget(label, drain_last, pap_guard.label)
                cfg.place_before(drain_last, (pap_guard.label, pap_prefetch.label))

            close = cfg.add_block(
                "tile_close",
                body=[Mark("phase_boundary", {"phase": "tile_close"})],
                term=Goto(EXIT),
                block_role=BlockRole.tile_close(),
            )
            for label in [
                label for label, block in gir.blocks.items()
                if label != close.label and EXIT in terminator_targets(block.term)
            ]:
                cfg.retarget(label, EXIT, close.label)
            close.body.extend(gir.blocks[EXIT].body)
            gir.blocks[EXIT].body = []

            setup = cfg.add_block(
                "tile_setup",
                body=[Mark("phase_boundary", {"phase": "tile_setup"}), *setup_pins],
                term=Goto(prologue_label),
                block_role=BlockRole.tile_setup(),
            )
            cfg.branch(close.label, counted_back_edge(
                Trips(variable, entry_sub), setup.label, EXIT))
            _bind_block(
                gir,
                close.label,
                _BlockBinding(loop_axis=outer_loop.axis, span=1),
            )

            cold = cfg.add_block(
                "pap_cold_load",
                body=list(cold_moves),
                term=Goto(setup.label),
                block_role=BlockRole.pap_cold_load(),
            )
            guard = cfg.add_block(
                "persist_guard",
                body=[Mark("phase_boundary", {"phase": "persist_guard"})],
                term=CondGoto(
                    Pred(variable, ">", Bound(const=entry_sub)),
                    cold.label,
                    EXIT,
                ),
                block_role=BlockRole.persist_guard(),
            )
            _bind_block(gir, guard.label, _BlockBinding(absolute=True, handoff=0))
            _bind_block(gir, prologue_label, _BlockBinding())
            cfg.place_before(
                prologue_label, (guard.label, cold.label, setup.label)
            )
            gir.entry = guard.label
        return gir


@CfgPattern.register(priority=300)
class TailedPipeline(PipelinePhases):
    """A pipeline the scaffold follows with a TAIL LOOP -- nested or not.

    The tail consumes the global-read address PAST the exit, where the solver cannot see it, so
    the exit pins it (`chunk_pin`) and the solver places the step.  The rotating LDS pointers are
    not pinned: the tail rebinds the read and the copy pointer to buffer 0 absolutely, so nothing
    past the exit reads the value the loop leaves them at.

    It is a pattern because it is topology: whether the modelled region is the whole loop nest
    is a target fact the profile carries, not something LoopIR states.
    """

    #: How far past the program the tail reads: a tail is the summation REMAINDER, shorter than
    #: one DepthU, so one chunk.
    STEP = 1

    def match(self, fragment, profile=None):
        return (
            profile is not None
            and getattr(profile, "exit_hands_off_to_tail", False)
            and _pipeline_parts(fragment) is not None
        )

    def emit(self, fragment, profile, *, include_dependencies=True, enclosing=None):
        from .gir.analyses.gr_increment import GrIncrementRegions

        gir = super().emit(
            fragment, profile, include_dependencies=include_dependencies,
            enclosing=enclosing,
        )
        # A pin carries a STEP, not a value: the exit is reached both with and without the loop
        # having run, and no one number is right on both.
        exit_body = gir.blocks[EXIT].body
        for unit in GrIncrementRegions._units(gir, list(gir.blocks)):
            exit_body.append(Mark("chunk_pin", {"unit": unit, "step": self.STEP}))
        return gir


@CfgPattern.register(priority=400)
class PersistentPipeline(CfgPattern):
    """One runtime loop around a whole pipeline: a plain persistent loop.

    The tile's own CFG is whatever pattern matches the loop body, unchanged; this wraps it::

        persist_guard -> tile_setup -> <pipeline> -> tile_close -> tile_setup | end

    ``tile_setup`` is the outer header.  The scaffold rebuilds every address and buffer pointer
    there, so a tile starts at generation 0 whatever the tile before left behind, and nothing is
    carried across the outer back-edge.  What does cross it is storage: the next tile fills the
    buffers the last one read, so its prologue keeps the waits on those reads.
    """

    @staticmethod
    def _tile_program(program):
        """The loop body as a program of its own, or None if this is not such a loop."""
        if len(program.body) != 1 or not isinstance(program.body[0], Loop):
            return None
        loop = program.body[0]
        if not _parameter_minus_constant(loop.hi - loop.lo)[0]:
            return None
        tile = Program(
            program.params, program.axes, program.operands, loop.body, program.agents
        )
        return tile if _pipeline_parts(tile) is not None else None

    def match(self, fragment, profile=None):
        return self._tile_program(fragment) is not None

    def emit(self, fragment, profile, *, include_dependencies=True):
        loop = fragment.body[0]
        tile = self._tile_program(fragment)
        gir = CfgPattern.match_root(tile, profile).emit(
            tile, profile, include_dependencies=include_dependencies,
            enclosing=fragment,
        )
        variable, sub = _parameter_minus_constant(loop.hi - loop.lo)
        prologue = gir.entry
        with CfgEdit(gir) as cfg:
            close = cfg.add_block(
                "tile_close",
                body=[Mark("phase_boundary", {"phase": "tile_close"})],
                term=Goto(EXIT),
                block_role=BlockRole.tile_close(),
            )
            for label in [
                label for label, block in gir.blocks.items()
                if label != close.label and EXIT in terminator_targets(block.term)
            ]:
                cfg.retarget(label, EXIT, close.label)
            # What the exit stated about the code past it is about the end of each tile.
            close.body.extend(gir.blocks[EXIT].body)
            gir.blocks[EXIT].body = []
            setup = cfg.add_block(
                "tile_setup",
                body=[Mark("phase_boundary", {"phase": "tile_setup"})],
                term=Goto(prologue),
                block_role=BlockRole.tile_setup(),
            )
            _bind_block(gir, setup.label, _BlockBinding(absolute=True, handoff=0))
            cfg.branch(close.label, counted_back_edge(
                Trips(variable, sub), setup.label, EXIT))
            guard = cfg.add_block(
                "persist_guard",
                body=[Mark("phase_boundary", {"phase": "persist_guard"})],
                term=CondGoto(
                    Pred(variable, ">", Bound(const=int(sub))), setup.label, EXIT),
                block_role=BlockRole.persist_guard(),
            )
            cfg.place_before(prologue, (guard.label, setup.label))
            gir.entry = guard.label
        return gir


def _rap_pap_spec(cond):
    """Extract ``(reuse_pred, reuse_loads, fill_pred, fill_loads)`` from a RAP PAP Cond, or None."""
    if not isinstance(cond, Cond) or cond.else_body:
        return None
    if len(cond.then_body) != 1 or not isinstance(cond.then_body[0], Cond):
        return None
    inner = cond.then_body[0]
    if not inner.then_body:
        return None
    if not all(isinstance(node, Movement) and node.op is TENSOR_LOAD for node in inner.then_body):
        return None
    if len(inner.else_body) != 1 or not isinstance(inner.else_body[0], Cond):
        return None
    fallback = inner.else_body[0]
    if fallback.else_body or not fallback.then_body:
        return None
    if not all(
        isinstance(node, Movement) and node.op is TENSOR_LOAD
        for node in fallback.then_body
    ):
        return None
    return (
        inner.pred,
        tuple(inner.then_body),
        fallback.pred,
        tuple(fallback.then_body),
    )


def _project_rap_pap_pred(loop_pred, axis_bindings=None):
    """Project a LoopIR next-tile PAP Compare (`lhs > rhs` or `lhs < rhs`) into a GIR Pred."""
    bound_pred = loop_pred.substitute(axis_bindings) if axis_bindings else loop_pred
    op = getattr(bound_pred, "op", None)
    if op == ">":
        diff = bound_pred.lhs - bound_pred.rhs
    elif op == "<":
        diff = bound_pred.rhs - bound_pred.lhs
    else:
        return None
    var_name, sub = _parameter_minus_constant(diff)
    if not var_name:
        return None
    return Pred(var_name, ">", Bound(const=int(sub)))


def _rap_tile_parts(tile_nodes):
    """Extract ``(prologue_nodes, [(k, sec_body), ...], iter_axis, trip_var, pap_spec)``."""
    segments = _marked_segments(tile_nodes)
    if PROLOGUE not in segments or STEADY not in segments:
        return None
    prologue_nodes = segments[PROLOGUE]
    steady_nodes = segments[STEADY]

    top_conds = [node for node in steady_nodes if isinstance(node, Cond)]
    if len(top_conds) == 1:
        pap_spec = None
        cursor = top_conds
    elif len(top_conds) == 2:
        pap_spec = _rap_pap_spec(top_conds[1])
        if pap_spec is None:
            return None
        cursor = [top_conds[0]]
    else:
        return None

    sections = []
    iter_axis = None
    trip_var = None
    while cursor:
        if len(cursor) != 1:
            return None
        cond = cursor[0]
        pred = cond.pred
        if getattr(pred, "op", None) != ">" or cond.else_body:
            return None
        var_name, rhs_const = _parameter_minus_constant(pred.lhs)
        if not var_name or rhs_const != 0:
            return None
        k_guard = _constant_value(pred.rhs)
        if k_guard is None:
            return None
        lets = [node for node in cond.then_body if isinstance(node, Let)]
        if len(lets) != 1:
            return None
        let_node = lets[0]
        k_val = _constant_value(let_node.value)
        if k_val is None or k_val != k_guard or k_val != len(sections):
            return None
        if iter_axis is None:
            iter_axis = let_node.axis
            trip_var = var_name
        elif let_node.axis is not iter_axis or var_name != trip_var:
            return None
        sections.append((int(k_val), let_node.body))
        cursor = [node for node in cond.then_body if isinstance(node, Cond)]

    if not sections or iter_axis is None:
        return None
    return prologue_nodes, tuple(sections), iter_axis, trip_var, pap_spec


@CfgPattern.register(priority=450)
class RapPipeline(CfgPattern):
    """Two-level persistent RAP pipeline with statically unrolled K sections.

    Matches LoopIR produced by ``RapLoopShape`` (with or without
    ``PrefetchAcrossPersistent``)::

        for resident in [0, G):
            let reuse = 0:   <fill tile: PROLOGUE + R guarded K-sections [+ PAP]>
            for reuse in [1, U): <reuse tile: PROLOGUE + R guarded K-sections [+ PAP]>

    Uses real rotating ``Gen``s and ``RelativePhase`` inside each K-section
    (``fill_k{k}`` / ``reuse_k{k}``) so every shared-memory reference, swap,
    global-read increment, and frame-contract edge is derived by the standard
    GIR analyses without special cases.
    """

    @staticmethod
    def _parts(program):
        if len(program.body) != 1:
            return None
        root = program.body[0]
        cold_loads = ()
        if isinstance(root, Loop):
            resident_loop = root
        elif isinstance(root, Cond):
            segments = _marked_segments(root.then_body)
            if PROLOGUE not in segments or STEADY not in segments:
                return None
            pro_conds = [
                node for node in segments[PROLOGUE] if isinstance(node, Cond)
            ]
            if len(pro_conds) != 1 or pro_conds[0].else_body:
                return None
            cold_loads = tuple(pro_conds[0].then_body)
            if not cold_loads or not all(
                isinstance(node, Movement) and node.op is TENSOR_LOAD
                for node in cold_loads
            ):
                return None
            steady_loops = [
                node for node in segments[STEADY] if isinstance(node, Loop)
            ]
            if len(steady_loops) != 1:
                return None
            resident_loop = steady_loops[0]
        else:
            return None

        g_var, g_sub = _parameter_minus_constant(resident_loop.hi - resident_loop.lo)
        if not g_var:
            return None
        if len(resident_loop.body) != 2:
            return None
        fill_let, reuse_loop = resident_loop.body
        if not (isinstance(fill_let, Let) and isinstance(reuse_loop, Loop)):
            return None
        if _constant_value(fill_let.value) != 0:
            return None
        if fill_let.axis is not reuse_loop.axis:
            return None
        u_var, u_sub = _parameter_minus_constant(reuse_loop.hi - reuse_loop.lo)
        if not u_var:
            return None
        fill_parts = _rap_tile_parts(fill_let.body)
        reuse_parts = _rap_tile_parts(reuse_loop.body)
        if fill_parts is None or reuse_parts is None:
            return None
        if len(fill_parts[1]) != len(reuse_parts[1]):
            return None
        if bool(cold_loads) != bool(fill_parts[4]):
            return None
        if bool(fill_parts[4]) != bool(reuse_parts[4]):
            return None
        return (
            resident_loop,
            g_var,
            int(g_sub),
            reuse_loop,
            u_var,
            int(u_sub),
            cold_loads,
            fill_parts,
            reuse_parts,
        )

    def match(self, fragment, profile=None):
        return self._parts(fragment) is not None

    def emit(self, fragment, profile, *, include_dependencies=True):
        (
            resident_loop,
            g_var,
            g_sub,
            reuse_loop,
            u_var,
            u_sub,
            cold_loads,
            fill_parts,
            reuse_parts,
        ) = self._parts(fragment)
        (
            fill_prologue_nodes,
            fill_sections,
            iter_axis,
            trip_var,
            fill_pap_spec,
        ) = fill_parts
        (
            reuse_prologue_nodes,
            reuse_sections,
            _reuse_iter,
            _reuse_trip,
            reuse_pap_spec,
        ) = reuse_parts
        R = len(fill_sections)
        has_pap = bool(cold_loads)

        gens = _allocate_gens(fragment, profile)
        builder = CfgBuilder(gens)
        builder.program.entry = "persist_guard"

        deps, issue_axes, source_issue_axes, agent_env = _projection_inputs(
            fragment, profile, include_dependencies
        )

        def _convert_pap(nodes):
            moves, _ = _convert_body(
                nodes,
                gens,
                deps,
                agent_env,
                absolute=True,
                profile=profile,
                before_loop=False,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            return [_dc_replace(inst, next_tile=True) for inst in moves]

        fill_cold_moves = []
        fill_pap_arms = ()
        reuse_pap_arms = ()
        if has_pap:
            # Cold loads execute once before the outer persistent loop.
            fill_cold_moves, _ = _convert_body(
                cold_loads,
                gens,
                deps,
                agent_env,
                absolute=True,
                profile=profile,
                before_loop=True,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            axis_bindings = {
                resident_loop.axis: resident_loop.lo,
                reuse_loop.axis: reuse_loop.lo,
            }
            f_reuse_pred, f_reuse_nodes, f_fill_pred, f_fill_nodes = fill_pap_spec
            fill_pap_arms = (
                (
                    _project_rap_pap_pred(f_reuse_pred, axis_bindings),
                    "reuse",
                    _convert_pap(f_reuse_nodes),
                ),
                (
                    _project_rap_pap_pred(f_fill_pred, axis_bindings),
                    "fill",
                    _convert_pap(f_fill_nodes),
                ),
            )
            r_reuse_pred, r_reuse_nodes, r_fill_pred, r_fill_nodes = reuse_pap_spec
            reuse_pap_arms = (
                (
                    _project_rap_pap_pred(r_reuse_pred, axis_bindings),
                    "reuse",
                    _convert_pap(r_reuse_nodes),
                ),
                (
                    _project_rap_pap_pred(r_fill_pred, axis_bindings),
                    "fill",
                    _convert_pap(r_fill_nodes),
                ),
            )

        # Tile prologues run inside the outer persistent loop (every tile after
        # the first follows a prior tile), so retain loop-carried WAR edges.
        fill_pro_body, _ = _convert_body(
            fill_prologue_nodes,
            gens,
            deps,
            agent_env,
            absolute=True,
            profile=profile,
            before_loop=False,
            issue_axes=issue_axes,
            source_issue_axes=source_issue_axes,
        )
        reuse_pro_body, _ = _convert_body(
            reuse_prologue_nodes,
            gens,
            deps,
            agent_env,
            absolute=True,
            profile=profile,
            before_loop=False,
            issue_axes=issue_axes,
            source_issue_axes=source_issue_axes,
        )

        peel_depth = max(
            _explicit_pipeline_depth(fragment),
            max(
                (
                    int(ref.phase.value) + 1
                    for inst in (*fill_cold_moves, *fill_pro_body)
                    if isinstance(inst, Move)
                    for ref in inst.dsts
                    if isinstance(ref.phase, AbsolutePhase)
                ),
                default=0,
            ),
        )

        def _convert_sections(sections):
            converted = []
            for k, sec_body in sections:
                body, _ = _convert_body(
                    sec_body,
                    gens,
                    deps,
                    {**agent_env, iter_axis: k},
                    absolute=False,
                    profile=profile,
                    carried=True,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                converted.append((k, body))
            return converted

        fill_sec_bodies = _convert_sections(fill_sections)
        reuse_sec_bodies = _convert_sections(reuse_sections)

        full_groups = [
            tuple(copy_unit(inst)[0])
            for inst in fill_cold_moves
            if copy_unit(inst)[0] is not None
        ]

        def _canon_unit(members):
            members = tuple(members)
            for grp in full_groups:
                if set(members) <= set(grp):
                    return grp
            return members

        def _setup_pins(unit_moves):
            pins = []
            seen_gr, seen_swap = set(), set()
            for inst in unit_moves:
                members, refs = copy_unit(inst)
                if members is None or not refs:
                    continue
                phase = refs[0].phase
                cold_gen = (
                    int(phase.value)
                    if isinstance(phase, AbsolutePhase)
                    else int(phase.delta)
                    if isinstance(phase, RelativePhase)
                    else 0
                )
                unit = _canon_unit(members)
                if unit not in seen_gr:
                    seen_gr.add(unit)
                    pins.append(Mark("chunk_pin", {"unit": unit, "chunk": cold_gen}))
                if unit not in seen_swap:
                    seen_swap.add(unit)
                    pins.append(
                        Mark(
                            "buffer_pin",
                            {"hop": "tensor_load", "unit": unit, "gen": cold_gen},
                        )
                    )
            return pins

        reuse_loaded_ops = {
            ref.tile.operand
            for inst in (
                *reuse_pro_body,
                *(i for _k, b in reuse_sec_bodies for i in b),
            )
            if isinstance(inst, Move) and inst.op in ("tensor_load", "ds_load", "global_load")
            for ref in inst.dsts
        }
        reuse_pin_moves = [
            inst for inst in fill_cold_moves
            if any(ref.tile.operand in reuse_loaded_ops for ref in inst.dsts)
        ]

        # Outer persistent entry guard.
        first_entry = "fill_pap_cold_load" if has_pap else "fill_setup"
        builder.add(
            Block(
                phase="persist_guard",
                block_role=BlockRole.persist_guard(),
                body=[Mark("phase_boundary", {"phase": "persist_guard"})],
                term=CondGoto(
                    Pred(g_var, ">", Bound(const=g_sub)),
                    first_entry,
                    EXIT,
                ),
            ),
            _BlockBinding(absolute=True, handoff=0) if has_pap else _BlockBinding(),
        )

        def _emit_tile(
            prefix,
            variant,
            pro_body,
            sec_bodies,
            *,
            cold_moves=(),
            pin_moves=(),
            pap_arms=(),
        ):
            cold_label = f"{prefix}_pap_cold_load"
            setup_label = f"{prefix}_setup"
            pro_label = f"{prefix}_prologue"
            pap_guard_label = f"{prefix}_pap_guard"
            close_label = f"{prefix}_close"
            sec_labels = [f"{prefix}_k{k}" for k, _body in sec_bodies]
            sec_exit = pap_guard_label if has_pap else close_label

            if cold_moves:
                builder.add(
                    Block(
                        phase=cold_label,
                        block_role=BlockRole.pap_cold_load(variant=variant),
                        body=list(cold_moves),
                        term=Goto(setup_label),
                    ),
                    _BlockBinding(absolute=True, handoff=0),
                )
            setup_body = [Mark("phase_boundary", {"phase": setup_label})]
            if has_pap:
                setup_body.extend(_setup_pins(pin_moves))
            builder.add(
                Block(
                    phase=setup_label,
                    block_role=BlockRole.tile_setup(variant=variant),
                    body=setup_body,
                    term=Goto(pro_label),
                ),
                _BlockBinding(absolute=True, handoff=0),
            )
            pro_block_body = [
                Mark("phase_boundary", {"phase": pro_label}),
                *pro_body,
            ]
            if not any(isinstance(inst, (Move, Mma)) for inst in pro_body):
                pro_block_body.append(Mark("guard_anchor", {}))
            builder.add(
                Block(
                    phase=pro_label,
                    block_role=BlockRole.prologue(peel_depth, variant=variant),
                    body=pro_block_body,
                    term=Goto(sec_labels[0]),
                ),
                _BlockBinding(absolute=True, handoff=0),
            )
            for (k, body), label in zip(sec_bodies, sec_labels):
                if k + 1 < R:
                    term = CondGoto(
                        Pred(trip_var, ">", Bound(const=k + 1)),
                        sec_labels[k + 1],
                        sec_exit,
                    )
                else:
                    term = Goto(sec_exit)
                builder.add(
                    Block(
                        phase=label,
                        block_role=BlockRole.rap_section(k, R, variant=variant),
                        body=[
                            Mark("phase_boundary", {"phase": label}),
                            *body,
                        ],
                        term=term,
                    ),
                    _BlockBinding(axis=iter_axis, value=k),
                )
            if has_pap:
                chain_arms = tuple(
                    (pred, f"{prefix}_pap_prefetch_{arm_name}")
                    for pred, arm_name, _moves in pap_arms
                )
                builder.add(
                    Block(
                        phase=pap_guard_label,
                        block_role=BlockRole.pap_guard(variant=variant),
                        body=[
                            Mark("phase_boundary", {"phase": pap_guard_label}),
                            Mark("guard_anchor", {}),
                        ],
                        term=CondChain(chain_arms, default=close_label),
                    ),
                    _BlockBinding(),
                )
                for _pred, arm_name, arm_moves in pap_arms:
                    pref_label = f"{prefix}_pap_prefetch_{arm_name}"
                    builder.add(
                        Block(
                            phase=pref_label,
                            block_role=BlockRole.pap_prefetch(variant=variant),
                            body=[
                                Mark("phase_boundary", {"phase": pref_label}),
                                *arm_moves,
                            ],
                            term=Goto(close_label),
                        ),
                        _BlockBinding(),
                    )
            builder.add(
                Block(
                    phase=close_label,
                    block_role=BlockRole.tile_close(variant=variant),
                    body=[Mark("phase_boundary", {"phase": close_label})],
                    term=Goto("reuse_guard"),
                ),
                _BlockBinding(),
            )

        _emit_tile(
            "fill",
            0,
            fill_pro_body,
            fill_sec_bodies,
            cold_moves=fill_cold_moves,
            pin_moves=fill_cold_moves,
            pap_arms=fill_pap_arms,
        )

        # Outer two-level LoopIR loop latch: more reuse tiles -> reuse_setup;
        # else more resident groups -> fill_setup; else exit.
        reuse_arms = (
            (Pred(u_var, ">", Bound(const=u_sub)), "reuse_setup"),
            (Pred(g_var, ">", Bound(const=g_sub + 1)), "fill_setup"),
        )
        builder.add(
            Block(
                phase="reuse_guard",
                block_role=BlockRole.rap_reuse_guard(),
                body=[Mark("phase_boundary", {"phase": "reuse_guard"})],
                term=CondChain(reuse_arms, default=EXIT),
            ),
            _BlockBinding(),
        )

        _emit_tile(
            "reuse",
            1,
            reuse_pro_body,
            reuse_sec_bodies,
            cold_moves=(),
            pin_moves=reuse_pin_moves,
            pap_arms=reuse_pap_arms,
        )

        builder.add(
            Block(
                phase=EXIT,
                block_role=BlockRole(),
                body=[],
                term=Return(),
            ),
            _BlockBinding(),
        )

        gir = builder.finish()
        if profile is not None:
            gir.meta.update(profile.as_meta())
        return gir


class LinearPhase(CfgPattern):
    """Fallback: one ordinary block for each Region."""

    def match(self, fragment, profile=None):
        return True

    def emit(self, fragment, profile, *, include_dependencies=True):
        gens = _allocate_gens(fragment, profile)
        builder = CfgBuilder(gens)
        regions = _region_bodies(fragment)
        labels = [
            tag if isinstance(tag, str) else tag.name.lower()
            for tag, _body in regions
        ]
        builder.program.entry = labels[0]
        deps, issue_axes, source_issue_axes, environment = (
            _projection_inputs(fragment, profile, include_dependencies)
        )
        for index, ((tag, body), label) in enumerate(zip(regions, labels)):
            converted, symbolic = _convert_body(
                body,
                gens,
                deps,
                environment,
                profile=profile,
                carried=tag in (STEADY, DRAIN),
                before_loop=tag is PROLOGUE,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            next_label = (
                labels[index + 1]
                if index + 1 < len(labels)
                else None
            )
            if symbolic:
                if len(symbolic) != 1:
                    raise RuntimeError(
                        "lowering supports one symbolic loop per block"
                    )
                loop = symbolic[0]
                variable, sub = _parameter_minus_constant(
                    loop.hi - loop.lo
                )
                exit_label = next_label or f"{label}_exit"
                term = counted_back_edge(
                    Trips(variable, sub),
                    label,
                    exit_label,
                )
            else:
                term = Goto(next_label) if next_label else Return()
            builder.add(
                Block(
                    phase=label,
                    block_role=_role(tag),
                    body=converted,
                    term=term,
                ),
                _BlockBinding(
                    loop_axis=symbolic[0].axis if symbolic else None,
                    span=1 if symbolic else 0,
                ),
            )
            if symbolic and next_label is None:
                builder.add(Block(
                    phase=exit_label,
                    block_role=BlockRole(),
                    body=[],
                    term=Return(),
                ))
        gir = builder.finish()
        if profile is not None:
            gir.meta.update(profile.as_meta())
        return gir


__all__ = [
    "CfgBuilder",
    "CfgPattern",
    "LinearPhase",
    "PipelinePhases",
    "NestedPipeline",
    "PersistentPipeline",
    "RapPipeline",
]
