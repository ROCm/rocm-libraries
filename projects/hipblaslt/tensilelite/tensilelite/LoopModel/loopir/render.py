# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Total human-readable rendering for LoopIR."""

from __future__ import annotations

from .expr import TRUE
from .model import (
    REGISTER,
    Compute,
    Cond,
    Let,
    Loop,
    Movement,
    Program,
    Region,
    Switch,
)
from .values import IMMEDIATE


def _coordinate(value, unbound):
    """One tile coordinate; an axis no Loop or Let binds spans its full range."""

    free = value.free_axes() & unbound
    if not free:
        return value.render()
    ranges = {axis: f"0:{axis.extent.render()}" for axis in free}
    if value.op == "axis":
        return ranges[value.args[0]]
    spans = ", ".join(sorted(
        f"{axis.name}={span}" for axis, span in ranges.items()
    ))
    return f"{value.render()} over ({spans})"


def _tile(tile, unbound):
    extra_count = len(tile.indices) - len(tile.operand.axes)
    extra = []
    for index, value in enumerate(tile.indices[:extra_count]):
        free_axes = tuple(value.free_axes())
        name = free_axes[0].name if len(free_axes) == 1 else f"extra{index}"
        extra.append((name, value))
    local = (
        (axis.name, value)
        for axis, value in zip(
            tile.operand.axes,
            tile.indices[extra_count:],
        )
    )
    coordinates = ", ".join(
        f"{name}={_coordinate(value, unbound)}"
        for name, value in (*extra, *local)
    )
    return f"{tile.operand.name}[{coordinates}]"


def _where(predicate):
    return (
        ""
        if predicate is TRUE or predicate.evaluate({}) is True
        else f" where {predicate.render()}"
    )


def _render_completion(value):
    if value is IMMEDIATE:
        return "immediate"
    return f"{value.name}@{value.counter_scope.name.lower()}"


def _transfer_label(transfer):
    return (
        "register"
        if transfer.source is REGISTER or transfer.destination is REGISTER
        else "local"
    )


def _render_movement(node, indent, out, unbound):
    pad = "  " * indent
    completion = _render_completion(node.completion)
    if len(node.transfers) == 1:
        transfer = node.transfers[0]
        out.append(
            f"{pad}{node.op.__name__.lower()} "
            f"{_transfer_label(transfer)}={_tile(transfer.local_tile, unbound)}  "
            f"{transfer.source.name.lower()} -> "
            f"{transfer.destination.name.lower()}  "
            f"completion={completion}"
        )
    else:
        out.append(
            f"{pad}{node.op.__name__.lower()} completion={completion}"
        )
        for transfer in node.transfers:
            out.append(
                f"{pad}  {_transfer_label(transfer)}="
                f"{_tile(transfer.local_tile, unbound)}  "
                f"{transfer.source.name.lower()} -> "
                f"{transfer.destination.name.lower()}"
            )
    for index in range(len(node.transfers)):
        effect = node.effect_for(index)
        out.append(
            f"{pad}  effect={_tile(effect.tile, unbound)}"
            f"{_where(effect.where)}"
        )


def _render_loop(node, indent, out, unbound):
    pad = "  " * indent
    loops = [node]
    body = node.body
    while len(body) == 1 and isinstance(body[0], Loop):
        loops.append(body[0])
        body = body[0].body
    clauses = ", ".join(
        f"{loop.axis.name} in "
        f"[{loop.lo.render()}, {loop.hi.render()})"
        for loop in loops
    )
    out.append(f"{pad}for {clauses}")
    inner = unbound - {loop.axis for loop in loops}
    _render_body(body, indent + 1, out, inner)


def _render_switch(node, indent, out, unbound):
    pad = "  " * indent
    rendered = []
    for value, body in node.cases:
        lines = []
        _render_body(body, indent + 1, lines, unbound)
        rendered.append((value, body, tuple(lines)))
    if rendered and not node.otherwise \
            and len({lines for _value, _body, lines in rendered}) == 1:
        values = ", ".join(str(value) for value, _body, _lines in rendered)
        out.append(
            f"{pad}switch {node.expression.render()} over {{{values}}}"
        )
        _render_body(rendered[0][1], indent + 1, out, unbound)
        return
    out.append(f"{pad}switch {node.expression.render()}")
    for value, body, _lines in rendered:
        out.append(f"{pad}  case {value}")
        _render_body(body, indent + 2, out, unbound)
    if node.otherwise:
        out.append(f"{pad}  otherwise")
        _render_body(node.otherwise, indent + 2, out, unbound)


def _render_let(node, indent, out, unbound):
    pad = "  " * indent
    bindings = []
    bound = {node.axis}
    if node.axis.extent.constant_value != 1:
        bindings.append((node.axis.name, node.value.render()))
    body = node.body
    while len(body) == 1 and isinstance(body[0], Let):
        nested = body[0]
        bound.add(nested.axis)
        if nested.axis.extent.constant_value != 1:
            bindings.append((nested.axis.name, nested.value.render()))
        body = nested.body
    inner = unbound - bound
    if not bindings:
        _render_body(body, indent, out, inner)
        return
    out.append(
        f"{pad}at "
        + ", ".join(f"{axis}={value}" for axis, value in bindings)
    )
    _render_body(body, indent + 1, out, inner)


def _render_body(nodes, indent, out, unbound):
    pad = "  " * indent
    for node in nodes:
        if isinstance(node, Region):
            if out and out[-1]:
                out.append("")
            out.append(f"{pad}--- {node.tag.name.lower()} ---")
        elif isinstance(node, Movement):
            _render_movement(node, indent, out, unbound)
        elif isinstance(node, Compute):
            reads = ", ".join(
                f"{_tile(value, unbound)}@register"
                for value in node.reads
            )
            writes = ", ".join(
                f"{_tile(value, unbound)}@register"
                for value in node.writes
            )
            out.append(
                f"{pad}{node.op.__name__.lower()} registers "
                f"read({reads}) -> write({writes})"
            )
        elif isinstance(node, Loop):
            _render_loop(node, indent, out, unbound)
        elif isinstance(node, Cond):
            if not node.then_body and not node.else_body:
                continue
            if not node.then_body and node.else_body:
                out.append(f"{pad}if not ({node.pred.render()})")
                _render_body(node.else_body, indent + 1, out, unbound)
            else:
                out.append(f"{pad}if {node.pred.render()}")
                _render_body(node.then_body, indent + 1, out, unbound)
            if node.then_body and node.else_body:
                out.append(f"{pad}else")
                _render_body(node.else_body, indent + 1, out, unbound)
        elif isinstance(node, Let):
            _render_let(node, indent, out, unbound)
        elif isinstance(node, Switch):
            _render_switch(node, indent, out, unbound)
        else:
            out.append(f"{pad}<{type(node).__name__}>")


def render(program: Program) -> str:
    params = ", ".join(param.name for param in program.params) or "-"
    axes = ", ".join(
        f"{axis.name}:{axis.extent.render()}"
        for axis in program.axes
    ) or "-"
    agents = ", ".join(
        f"{axis.name}:{axis.extent.render()}@{scope.name.lower()}"
        for axis, scope in program.agents
    ) or "-"
    out = [
        f"program shape={program.shape or 'hand-authored'} "
        f"params({params}) agents({agents})",
        f"  axes: {axes}",
        "  operands:",
        *(
            f"    {operand.name}[{', '.join(axis.name for axis in operand.axes)}] "
            f"{operand.role.name.lower()}"
            for operand in program.operands
        ),
        "  schedule:",
    ]
    # The body spends its indent on nesting rather than on clearing the header.
    # Agent axes are not included: each agent's own index, not a range.
    _render_body(program.body, 0, out, frozenset(program.axes))
    return "\n".join(out)


__all__ = ["render"]
