# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Run-time gates for compiled-in presence features of the tiled attention bodies.

A presence feature is compiled in (its IR is emitted) and then gated at run time
by one bit of an i32 ``presence_flags`` kernarg, which is declared last in the
ABI and only in the flag-driven modes. Modes (``spec.presence_mode``):

* ``static``  - the shipped build: the feature IR is emitted when its compile-time
                flag is set, with no gate IR.
* ``uniform`` - a per-site uniform branch on the feature's bit.
* ``merged``  - as ``placed`` without the early next-tile issue: the features of one
                tile share one uniform gate each, at the original memory-free position.
* ``early``   - the next-tile K/V issue moves ahead of the score math; gates stay
                per site.
* ``placed``  - ``merged`` gates, emitted after the early next-tile K/V issue so the
                gate is taken while VMEM is in flight.

Runtime-flag features (``rocke.helpers.runtime_params``) and presence modes are
mutually exclusive on one spec, so a gate here is never combined with a runtime
flag gate.
"""

from __future__ import annotations

import contextlib
from typing import Callable, Optional, Sequence

from rocke.core.ir import F32, I32, IRBuilder, Value

MODES = ("static", "uniform", "placed", "merged", "early")
FLAG_BITS = {
    "alibi": 1,
    "qq_bias": 2,
    "additive_bias": 4,
    "sinks": 8,
    "emit_lse": 16,
    "softcap": 32,
}
_FLAG_MODES = ("uniform", "placed", "merged", "early")


def declare_presence_flags(b: IRBuilder, mode: str) -> Optional[Value]:
    """The i32 ``presence_flags`` kernarg; declared only in the flag-driven modes."""
    if mode in _FLAG_MODES:
        return b.param("presence_flags", I32)
    return None


def gate_cond(
    b: IRBuilder, mode: str, feature: str, *, flags: Optional[Value]
) -> Optional[Value]:
    """The i1 gate for ``feature`` (bit ``FLAG_BITS[feature]`` of ``flags``); None in static mode."""
    if mode == "static":
        return None
    bit = b.const_i32(FLAG_BITS[feature])
    return b.cmp_ne(b.land(flags, bit), b.const_i32(0))


def apply(
    b: IRBuilder,
    cond: Optional[Value],
    score: Value,
    body: Callable[[Value], Value],
) -> Value:
    """``body(score)`` under the gate; ``score`` unchanged when the gate is off."""
    if cond is None:
        return body(score)
    br = b.scf_if_else(cond, result_types=[F32])
    with br as (then_ctx, else_ctx):
        with then_ctx:
            b.scf_yield(body(score))
        with else_ctx:
            b.scf_yield(score)
    (value,) = br.results
    return value


def values(
    b: IRBuilder,
    cond: Optional[Value],
    defaults: Callable[[], Sequence[Value]] | Sequence[Value],
    body: Callable[[], Sequence[Value]],
) -> list[Value]:
    """Prologue values: ``body()`` under the gate, ``defaults`` when off.

    ``defaults`` is a thunk so the static (shipped) form emits no default constants
    and keeps its SSA numbering.
    """
    if cond is None:
        return list(body())
    defaults = list(defaults() if callable(defaults) else defaults)
    br = b.scf_if_else(cond, result_types=[d.type for d in defaults])
    with br as (then_ctx, else_ctx):
        with then_ctx:
            b.scf_yield(*body())
        with else_ctx:
            b.scf_yield(*defaults)
    return list(br.results)


def lse_gate(b: IRBuilder, cond: Optional[Value]):
    """Uniform outer guard for the LSE stores (a context manager)."""
    return contextlib.nullcontext() if cond is None else b.scf_if(cond)
