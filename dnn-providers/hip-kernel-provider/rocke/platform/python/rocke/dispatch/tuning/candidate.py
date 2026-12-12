# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The tuned candidate every family builds the same way.

By default it is opt-in: admitted only when the request names both its
``algorithm`` and ``spec_id``. A family whose ``auto`` is itself one
configuration of a registered variant passes ``route_auto`` (and optionally
``auto_knobs``) and gets a candidate that also answers ``auto``. Its
configuration comes from the request's ``tuning_knobs`` (rebuilt directly),
else its ``tuning_id`` (``auto``: on an ``auto`` ``spec_id`` with no tuning
pin, the ``auto_knobs`` stack if given, else the space's default; otherwise a
search of the space). ``support`` and
``select_spec`` share one resolution per request.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields, is_dataclass, replace
from functools import lru_cache
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

from ..core import (
    Capability,
    KernelCandidate,
    OperatorRequest,
    normalize_selector,
    opt_in_probe,
    selector_matches,
)
from .axes import value_type_key
from .identity import key_of
from .space import KnobSpace, Verdict
from .walk import current_sweep_level


def _request_type_key(req: Any) -> Any:
    """Type signature covering every request field plus ``tuning_knobs``."""
    if is_dataclass(req):
        return tuple(
            (f.name, value_type_key(getattr(req, f.name)))
            for f in dataclass_fields(req)
        )
    knobs = getattr(req, "tuning_knobs", ())
    return (type(req), tuple((k, value_type_key(v)) for k, v in knobs))


def explicitly_pinned(req, algorithm: str, spec_id: str) -> bool:
    """Whether ``req`` names this opt-in candidate: both ``algorithm`` and
    ``spec_id`` must match (sweeps pin both through ``opt_in_probe``)."""
    return normalize_selector(req.spec_id) == normalize_selector(
        spec_id
    ) and normalize_selector(req.algorithm) == normalize_selector(algorithm)


def carries_tuning_pin(req) -> bool:
    """Whether ``req`` pins a configuration itself: a ``tuning_id`` other
    than ``auto`` (blank counts as ``auto``) or any ``tuning_knobs``."""
    return (req.tuning_id.strip() or "auto") != "auto" or bool(dict(req.tuning_knobs))


def resolve_pinned(
    req,
    *,
    default: Callable[[], Verdict],
    canonicalize: Callable[[dict], Verdict],
    find: Callable[[str], Optional[Any]],
) -> Verdict:
    """The configuration ``req`` pins on an admitted candidate.

    The recorded knobs (possibly empty: the default configuration) are rebuilt
    directly and must reproduce the id's ``config_key``; the display stem of
    the id is not compared. Only when no knobs were recorded and the empty set
    does not reproduce the key does a bare id fall back to searching the
    production set (bounded; full-space ids need their knobs).
    A pin that does not resolve is refused with the reason; the candidate never
    substitutes another configuration.
    """
    if not carries_tuning_pin(req):
        return default()
    wanted = req.tuning_id.strip() or "auto"
    knobs = dict(req.tuning_knobs)
    spec, why = canonicalize(knobs)
    if wanted == "auto":
        return spec, why
    key = key_of(wanted)
    if spec is not None and spec.config_key == key:
        return spec, "ok"
    if knobs:
        if spec is None:
            return None, why
        return None, (
            f"stored tuning_id {wanted!r} is stale: tuning_knobs canonicalize to "
            f"tuning_id {spec.tuning_id!r} (config_key {spec.config_key!r}), not "
            f"config_key {key!r}; the knobs, the defaults they are relative to, "
            "or the identity schema changed; re-sweep/revalidate and replace the "
            "stored tuning_id; no fallback was selected"
        )
    found = find(wanted)
    if found is None:
        current = (
            ""
            if spec is None
            else f"; this candidate's current default is {spec.tuning_id!r}"
        )
        return None, (
            f"unknown tuning_id {wanted!r}: no production spec has config_key "
            f"{key!r}{current}. A full-space id must be pinned with its "
            "tuning_knobs; an id generated under older defaults or an older "
            "identity schema must be re-swept/revalidated and replaced. No "
            "fallback was selected"
        )
    return found, "ok"


def make_tuned_candidate(
    *,
    name: str,
    family: str,
    algorithm: str,
    spec_id: str,
    abi_version: str,
    priority: int,
    capability: Capability,
    space: KnobSpace,
    base: Callable[[Any], Any],
    request_errors: Callable[[Any], Sequence[str]],
    signature: Callable[[Any], Sequence[Any]],
    build: Callable[[Any, str], Any],
    bind_torch: Callable[..., Any],
    grid: Callable[[Any, Any], Tuple[int, int, int]],
    block: Callable[[Any], Tuple[int, int, int]] = lambda spec: spec.launch_block(),
    precheck: Optional[Callable[[Any], Tuple[bool, str]]] = None,
    route_auto: Optional[Callable[[Any], Tuple[bool, str]]] = None,
    auto_knobs: Optional[Callable[[Any], Mapping[str, Any]]] = None,
) -> KernelCandidate:
    """A candidate over ``space``, opt-in unless ``route_auto`` is given.

    ``base(req)`` is the input the space builds from for one request (raise
    ``ValueError`` when the request cannot have one). It must be a pure function
    of the request's hash/equality-visible fields: the result is memoized and
    shared by pin resolution, sweeps and sampling. Device or process state must
    first be normalized into the request. ``precheck(req)`` is any request-level
    gate to run before resolving (a backend coverage check); it sees the request
    pinned to this candidate. The remaining callables are the family's build,
    signature, grid and Torch binding for its tuned spec.

    ``route_auto(req)`` makes the candidate answer production ``auto`` too
    (``opt_in=False``): a request whose ``algorithm`` / ``spec_id`` are ``auto``
    or name this candidate is resolved as if it pinned both, and for one whose
    ``spec_id`` is ``auto``, ``route_auto`` says whether this candidate takes it
    (``(False, why)`` leaves it to another candidate). Without it the candidate
    is opt-in. ``auto_knobs(req)`` (with ``route_auto`` only) gives the knobs an
    ``auto`` request with no tuning pin (``tuning_id`` ``auto``, no
    ``tuning_knobs``) runs on this candidate, resolved as ``tuning_knobs`` are
    (a knob the request cannot read drops); an empty mapping runs the space's
    default. A request that carries its own tuning pin resolves it as given.
    Knobs that do not resolve on a request whose space default does are a
    family data error and raise ``RuntimeError`` with the reason; ``auto``
    never quietly runs another configuration. Without ``auto_knobs``, ``auto``
    runs the space's default.
    """
    if auto_knobs is not None and route_auto is None:
        raise ValueError(f"{name}: auto_knobs needs route_auto")

    def routed(req) -> Tuple[Optional[Any], str]:
        """``req`` pinned to this candidate, or ``(None, why)`` if it does not
        name (or, with ``route_auto``, route to) this candidate."""
        if route_auto is None:
            if not explicitly_pinned(req, algorithm, spec_id):
                return None, (
                    f"opt-in: pin algorithm={algorithm!r} and spec_id={spec_id!r}"
                )
            return req, "ok"
        ok, why = selector_matches(req, candidate)
        if not ok:
            return None, why
        if normalize_selector(req.spec_id) == "auto":
            ok, why = route_auto(req)
            if not ok:
                return None, why
            probe = opt_in_probe(req, candidate)
            pinned = carries_tuning_pin(req)
            knobs = auto_knobs(req) if auto_knobs is not None and not pinned else None
            if knobs:
                stacked = replace(probe, tuning_knobs=dict(knobs))
                found, why = resolve(stacked)
                if found is not None:
                    return stacked, "ok"
                # A request the space cannot build at all is refused below with
                # the base's reason; one it can build must take the stack.
                if resolve(probe)[0] is not None:
                    raise RuntimeError(
                        f"{name}: auto knobs {dict(knobs)!r} do not resolve on "
                        f"a request whose default configuration does: {why}"
                    )
            return probe, "ok"
        return opt_in_probe(req, candidate), "ok"

    @lru_cache(maxsize=32)
    def _resolve_base_typed(req, _type_key):
        try:
            return base(req), "ok"
        except ValueError as e:
            return None, str(e)

    def resolve_base(req):
        return _resolve_base_typed(req, _request_type_key(req))

    @lru_cache(maxsize=32)
    def _resolve_typed(req, _type_key) -> Verdict:
        b, why = resolve_base(req)
        if b is None:
            return None, why
        return resolve_pinned(
            req,
            default=lambda: space.default(b),
            canonicalize=lambda knobs: space.canonicalize(b, knobs),
            find=lambda wanted: space.find(b, wanted),
        )

    def resolve(req) -> Verdict:
        # Python treats 4 == 4.0 and 1 == True as equal cache keys; include
        # request and tuning_knobs value types so a cached valid pin cannot
        # bypass type refusal for an equal-valued malformed pin (or poison it).
        return _resolve_typed(req, _request_type_key(req))

    def support(req: OperatorRequest) -> Tuple[bool, str]:
        errors = request_errors(req)
        if errors:
            return False, "; ".join(errors)
        pinned, why = routed(req)
        if pinned is None:
            return False, why
        if precheck is not None:
            ok, why = precheck(pinned)
            if not ok:
                return False, why
        spec, why = resolve(pinned)
        return spec is not None, why

    def select(req: OperatorRequest):
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"{name} does not support request: {why}")
        return resolve(routed(req)[0])[0]

    def sweep(req: OperatorRequest):
        if not candidate.admits(req)[0]:
            return ()
        b, _why = resolve_base(routed(req)[0])
        return space.stream(b, current_sweep_level())

    def sample(req: OperatorRequest, n: int, seed: int):
        if not candidate.admits(req)[0]:
            return ()
        b, _why = resolve_base(routed(req)[0])
        return space.sample(b, n, seed)

    def search(req: OperatorRequest):
        probe = opt_in_probe(req, candidate)
        ok, why = candidate.admits(probe)
        if not ok:
            raise ValueError(f"{name} does not admit the request: {why}")
        b, why = resolve_base(probe)
        if b is None:
            raise ValueError(f"{name} has no tuning base for the request: {why}")
        return space, b

    candidate = KernelCandidate(
        name=name,
        family=family,
        algorithm=algorithm,
        spec_id=spec_id,
        abi_version=abi_version,
        priority=priority,
        capability=capability,
        _supports=support,
        select_spec=select,
        signature=signature,
        grid=grid,
        block=block,
        sweep_space=sweep,
        sample_space=sample,
        search_space=search,
        build=build,
        bind_torch=bind_torch,
        opt_in=route_auto is None,
    )
    return candidate
