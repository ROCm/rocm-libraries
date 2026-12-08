# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run-time feature flags that cost ~nothing when off.

A kernel that compiles a feature in (its IR is emitted) can let the launcher
switch it off per launch without paying for the disabled code. The launcher
passes one i32 kernarg whose bits are the flags; the kernel reads that word
once in its prologue, so every gate is an SGPR compare of a wave-uniform value.

Rules this module encodes (gfx950 unified 2D tiled attention): a gate is an
*integer* compare of the flags kernarg, computed once and
never per site (gfx9 has no SALU f32 compare); a prologue or epilogue feature
may branch per site (``uniform_if``); an in-loop feature must be hoisted above
the loop (``unswitch``): one uniform branch selects two loop copies, so the
off copy carries no gate. Select/predication is deliberately not offered: for
features with loads or heavy math it costs the feature's full compute when off.

API::

    flags = RuntimeFlags(("sinks", "softcap"))          # bit i = names[i]
    word = flags.declare(b)                             # i32 kernarg, last param
    gate = flags.flag("sinks")                          # i1, SGPR, computed here
    m = uniform_if(b, gate, then_fn, else_fn, result_types=[F32] * n)
    out = unswitch(b, flags.flag("softcap"), loop_fn, result_types=types)
    get = hoist_uniform(b, "rope_scale", lambda b: ..., recompute=False)
    sb = flags.append_signature(sb)                     # launcher signature
    word_value = flags.pack(["sinks"])                  # launcher kernarg value

Misuse raises: an i1 gate that is not a ``RuntimeFlags`` gate (an f32 condition,
or a per-lane compare), ``flag()`` before ``declare()``, a gate or hoist emitted
inside a loop body, and an ``unswitch`` branch whose copies yield different
types. Callers name the loop values of each ``unswitch`` copy with the copy's
``"on"``/``"off"`` tag: the copies share one function, so the names must differ.
"""

from __future__ import annotations

import contextlib
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence

from rocke.core.ir import I1, I32, IRBuilder, Type, Value

FLAG_PARAM = "runtime_flags"
MAX_FLAGS = 31  # bit 31 is the i32 sign bit; keep every mask a positive literal

_HOISTED: weakref.WeakKeyDictionary[IRBuilder, set[str]] = weakref.WeakKeyDictionary()


class RuntimeFlags:
    """Named bits of one i32 kernarg, declared last in the kernel's parameters."""

    def __init__(self, names: Sequence[str]) -> None:
        names = tuple(names)
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate runtime flag names: {names}")
        if len(names) > MAX_FLAGS:
            raise ValueError(
                f"at most {MAX_FLAGS} runtime flags per kernarg, got {len(names)}"
            )
        self.names: tuple[str, ...] = names
        self.bits = {n: 1 << i for i, n in enumerate(names)}
        self._word: Value | None = None
        self._gates: dict = {}

    def __bool__(self) -> bool:
        return bool(self.names)

    def __contains__(self, name: str) -> bool:
        return name in self.bits

    def declare(self, b: IRBuilder) -> Value | None:
        """Declare the flags kernarg and compute every gate once, in the prologue.

        Declare after every other parameter: the word is the last kernarg, so
        the launch signature (``append_signature``) matches. Declaring with no
        names emits nothing, so a kernel with no runtime flags keeps its IR.
        """
        if self._word is not None:
            raise RuntimeError("runtime flags already declared on this kernel")
        if not self.names:
            return None
        _refuse_inside_loop(b, "declare runtime flags")
        self._word = b.param(FLAG_PARAM, I32)
        for name in self.names:
            gate = b.cmp_ne(
                b.land(self._word, b.const_i32(self.bits[name])), b.const_i32(0)
            )
            gate._rt_flag = (self, name)  # type: ignore[attr-defined]
            self._gates[name] = gate
        return self._word

    def flag(self, name: str) -> Value:
        """The i1 gate of ``name``, computed by :meth:`declare` in the prologue."""
        if name not in self.bits:
            raise KeyError(f"runtime flag {name!r} is not one of {self.names}")
        if self._word is None:
            raise RuntimeError(f"runtime flag {name!r} used before declare()")
        return self._gates[name]

    def word(self) -> Value:
        """The flags kernarg itself: the i32 word the launcher passes, uniform and held in an SGPR."""
        if self._word is None:
            raise RuntimeError("runtime flags word used before declare()")
        return self._word

    def profile_index(self, b: IRBuilder, profiles: Sequence[Iterable[str]]) -> Value:
        """The i32 index of the listed profile the flags word holds, for :func:`index_switch`.

        Profile ``i`` has index ``i``. Any other word takes the last profile's index (the fallback arm,
        as the k-way ``runtime_profiles`` selection does), so the host must pass a listed word. Emitted
        in the prologue: k - 1 compares and selects.
        """
        if self._word is None:
            raise RuntimeError("runtime flag profile index used before declare()")
        _refuse_inside_loop(b, "select a runtime-flag profile index")
        index = b.const_i32(len(profiles) - 1)
        for i in reversed(range(len(profiles) - 1)):
            hit = b.cmp_eq(self._word, b.const_i32(self.pack(profiles[i])))
            index = b.select(hit, b.const_i32(i), index)
        return index

    def profile(self, b: IRBuilder, enabled: Iterable[str]) -> Value:
        """The i1 gate ``flags == pack(enabled)``: one profile of a k-way selection.

        An exact compare of the flags kernarg (uniform, held in an SGPR), emitted where it
        is used: prologue, outside loops. The host must pass a word of a listed profile.
        """
        if self._word is None:
            raise RuntimeError("runtime flag profile used before declare()")
        _refuse_inside_loop(b, "compare runtime-flag profiles")
        gate = b.cmp_eq(self._word, b.const_i32(self.pack(enabled)))
        gate._rt_flag = (self, "profile")  # type: ignore[attr-defined]
        return gate

    def any_of(self, b: IRBuilder, enabled: Iterable[str]) -> Value:
        """The i1 gate ``flags & pack(enabled) != 0``: on when any named flag is set (merged copies)."""
        if self._word is None:
            raise RuntimeError("runtime flag any_of used before declare()")
        _refuse_inside_loop(b, "compare runtime-flag sets")
        gate = b.cmp_ne(
            b.land(self._word, b.const_i32(self.pack(enabled))), b.const_i32(0)
        )
        gate._rt_flag = (self, "any")  # type: ignore[attr-defined]
        return gate

    def append_signature(self, sb):
        """Append the flags kernarg to a ``SignatureBuilder`` (no-op with no names)."""
        if self.names:
            sb.scalar(FLAG_PARAM, "i32")
        return sb

    def pack(self, enabled: Iterable[str]) -> int:
        """The flags kernarg value with the named flags set."""
        word = 0
        for name in enabled:
            if name not in self.bits:
                raise KeyError(f"runtime flag {name!r} is not one of {self.names}")
            word |= self.bits[name]
        return word


def _owner(gate: Value):
    return getattr(gate, "_rt_flag", None)


def _check_gate(gate: Value, op: str) -> None:
    if not isinstance(gate, Value):
        raise TypeError(
            f"{op} needs an i1 runtime-flag gate, got {type(gate).__name__}"
        )
    if gate.type != I1:
        raise TypeError(
            f"{op} needs an i1 runtime-flag gate, got {gate.type.name}: a float "
            "condition is an fcmp, which gfx9 cannot evaluate on the SALU; gate on an "
            "integer compare of the flags kernarg (RuntimeFlags.flag)"
        )
    if _owner(gate) is None:
        raise ValueError(
            f"{op} gate must come from RuntimeFlags.flag(): a condition computed per "
            "site is not a prologue-held SGPR gate"
        )


def _refuse_inside_loop(b: IRBuilder, op: str) -> None:
    if b._enclosing_loop_value_names():
        raise RuntimeError(
            f"cannot {op} inside a loop body: gates are computed once in the prologue, "
            "and an in-loop feature is hoisted with unswitch() above the loop"
        )


def _checked(vals, result_types: Sequence[Type]) -> list[Value]:
    vals = list(vals)
    if len(vals) != len(result_types):
        raise ValueError(
            f"branch yields {len(vals)} values, expected {len(result_types)}"
        )
    for i, (v, t) in enumerate(zip(vals, result_types)):
        if v.type != t:
            raise TypeError(
                f"branch value {i} has type {v.type.name}, expected {t.name}"
            )
    return vals


def uniform_scope(b: IRBuilder, gate: Value | None):
    """``with uniform_scope(b, gate):`` emits its body under a uniform branch.

    ``gate=None`` (the feature is compiled out or compiled in without a runtime
    flag) emits no branch and no IR, so the body is the shipped code. The body
    yields nothing; the same checks as :func:`uniform_if` apply.
    """
    if gate is None:
        return contextlib.nullcontext()
    _check_gate(gate, "uniform_scope")
    _refuse_inside_loop(b, "emit uniform_scope")
    return _uniform_block(b, gate)


@contextlib.contextmanager
def _uniform_block(b: IRBuilder, gate: Value) -> Iterator[None]:
    with b.scf_if(gate):
        yield


def uniform_if(
    b: IRBuilder,
    gate: Value,
    then_fn: Callable[[], object],
    else_fn: Callable[[], object] | None = None,
    *,
    result_types: Sequence[Type] = (),
) -> list[Value] | None:
    """A uniform branch on a flag gate, for prologue and epilogue code.

    With ``result_types``, each branch returns values of those types and the
    result is their list (an ``scf.if_else`` phi); ``else_fn`` is then required.
    Without, the branches are effects only. Not for loop bodies: use
    :func:`unswitch` there.
    """
    _check_gate(gate, "uniform_if")
    _refuse_inside_loop(b, "emit uniform_if")
    if result_types:
        if else_fn is None:
            raise ValueError("uniform_if with result_types needs else_fn")
        br = b.scf_if_else(gate, result_types=list(result_types))
        with br as (then_ctx, else_ctx):
            with then_ctx:
                b.scf_yield(*_checked(then_fn(), result_types))
            with else_ctx:
                b.scf_yield(*_checked(else_fn(), result_types))
        return list(br.results)
    if else_fn is None:
        with uniform_scope(b, gate):
            then_fn()
        return None
    br = b.scf_if_else(gate)
    with br as (then_ctx, else_ctx):
        with then_ctx:
            then_fn()
        with else_ctx:
            else_fn()
    return None


def unswitch(
    b: IRBuilder,
    gate: Value,
    loop_fn: Callable[[bool], Sequence[Value]],
    *,
    result_types: Sequence[Type] = (),
) -> list[Value]:
    """Loop unswitching: one uniform branch above a loop, two loop copies.

    ``loop_fn(feature_on)`` emits one complete loop (``scf_for_iter``) with the
    feature bound on or off and returns the loop's results, which must have
    ``result_types``. The branch yields them, so the loop-carried values flow
    through the ``scf.if_else``. The off copy carries no gate; the on copy is a
    separate loop body.

    Nest one call per feature for several: ``unswitch(b, g1, lambda on1:
    unswitch(b, g2, lambda on2: loop(on1, on2), result_types=t), result_types=t)``
    emits four copies. Copy-count grows as 2**features.
    """
    _check_gate(gate, "unswitch")
    _refuse_inside_loop(b, "unswitch")
    types = list(result_types)
    br = b.scf_if_else(gate, result_types=types)
    with br as (then_ctx, else_ctx):
        with then_ctx:
            vals = _checked(loop_fn(True), types) if types else loop_fn(True)
            if types:
                b.scf_yield(*vals)
        with else_ctx:
            vals = _checked(loop_fn(False), types) if types else loop_fn(False)
            if types:
                b.scf_yield(*vals)
    return list(br.results)


def index_switch(
    b: IRBuilder,
    index: Value,
    copies: Sequence[Callable[[], Sequence[Value]]],
    *,
    result_types: Sequence[Type] = (),
) -> list[Value]:
    """Computed jump: one uniform ``scf.index_switch`` with one branch per copy.

    ``copies[i]()`` emits case ``i``, a complete loop with its features bound, and returns its
    values, which must have ``result_types``. An index past the table runs the last copy. The index
    is a uniform i32: the flags word (:meth:`RuntimeFlags.word`) or a profile index
    (:meth:`RuntimeFlags.profile_index`). The LLVM lowering emits one ``switch``; the direct compiler lowers it to a computed jump.
    """
    _refuse_inside_loop(b, "emit an index_switch")
    types = list(result_types)
    sw = b.scf_index_switch(index, len(copies), result_types=types)
    with sw as cases:
        for case, emit in zip(cases, copies):
            with case:
                vals = _checked(emit(), types) if types else emit()
                if types:
                    b.scf_yield(*vals)
    return list(sw.results)


def hoist_uniform(
    b: IRBuilder,
    name: str,
    fn: Callable[[IRBuilder], Value],
    *,
    recompute: bool = False,
) -> Callable[[], Value]:
    """A wave-uniform value derived once, outside any loop, for later reads.

    Default: ``fn(b)`` is emitted now (the prologue) and the getter returns that
    one SSA value, so it is held in an SGPR across the loop. ``recompute=True``
    emits nothing now; each getter call re-emits ``fn(b)`` at its use. Choose it
    for cheap SALU derivations that would otherwise spill to VGPRs and cost a
    ``v_readlane`` per iteration. ``name`` is unique per builder.
    """
    names = _HOISTED.setdefault(b, set())
    if name in names:
        raise ValueError(f"uniform value {name!r} already hoisted on this kernel")
    names.add(name)
    if recompute:
        return lambda: _uniform_value(name, fn(b))
    _refuse_inside_loop(b, f"hoist uniform value {name!r}")
    value = _uniform_value(name, fn(b))
    return lambda: value


def _uniform_value(name: str, v) -> Value:
    if not isinstance(v, Value):
        raise TypeError(
            f"hoisted uniform {name!r} must be an SSA Value, got {type(v).__name__}"
        )
    return v
