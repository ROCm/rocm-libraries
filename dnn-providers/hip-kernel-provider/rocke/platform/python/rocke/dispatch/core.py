# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dispatcher data contracts shared by operator families.

This module is intentionally operator-agnostic. Op-specific request types,
algorithm names, ABI versions, and candidate factories belong in their family
modules (for example, :mod:`rocke.dispatch.gemm`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass, replace
from typing import (
    Any,
    Callable,
    Hashable,
    Iterable,
    Mapping,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

from ..core.arch import known_arches, listed_arch_for


def stable_json_hash(payload: Mapping[str, Any], *, n: int = 16) -> str:
    """Stable short SHA256 over JSON-serializable dispatcher payloads."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:n]


def _spec_payload(spec: Any) -> Any:
    """What a spec's hash covers: its explicit ``identity()`` when it declares
    one (so wrapper metadata stays out), else every dataclass field."""
    identity = getattr(spec, "identity", None)
    if callable(identity):
        return identity()
    return asdict(spec)


def spec_identity(spec: Any) -> str:
    """Stable identity for one sweep spec, used to dedupe ``sweep_space``.

    Specs with an ``identity()`` method hash that payload; other dataclass specs
    hash every field through :func:`stable_json_hash`; everything else falls
    back to ``kernel_name()`` or ``repr``. Family wrappers that already have a
    tighter key (MoE's ``_struct``, grouped-conv kernel names) pass that key
    instead of this default.
    """
    if callable(getattr(spec, "identity", None)):
        return stable_json_hash(spec.identity(), n=16)
    if is_dataclass(spec) and not isinstance(spec, type):
        try:
            return stable_json_hash(asdict(spec), n=16)
        except (TypeError, ValueError):
            pass
    kernel_name = getattr(spec, "kernel_name", None)
    if callable(kernel_name):
        try:
            return str(kernel_name())
        except TypeError:
            pass
    return repr(spec)


def opt_in_probe(
    request: OperatorRequest, candidate: KernelCandidate
) -> OperatorRequest:
    """Copy of ``request`` with this candidate's ``algorithm`` / ``spec_id`` pinned.

    Opt-in candidates refuse ``algorithm='auto'``. A sweep has to name them the
    same way a caller would pin production traffic, without mutating the original
    request (which must stay ``auto`` for the next candidate). Requests that do
    not carry those fields are returned unchanged.
    """
    updates: dict[str, str] = {}
    if hasattr(request, "algorithm"):
        updates["algorithm"] = candidate.algorithm
    if hasattr(request, "spec_id"):
        updates["spec_id"] = candidate.spec_id
    if not updates:
        return request
    try:
        return replace(request, **updates)
    except TypeError:
        return request


def pin_to_spec(
    request: OperatorRequest, candidate: KernelCandidate, spec: Any
) -> OperatorRequest:
    """``request`` pinned to exactly ``spec``: the candidate's selectors, and
    for a tuned spec on a tunable request its ``tuning_id`` and knobs, so the
    request reselects what ran and ``request_hash`` tells configurations apart.
    """
    pinned = opt_in_probe(request, candidate)
    if not (hasattr(pinned, "tuning_id") and hasattr(pinned, "tuning_knobs")):
        return pinned
    tuned = str(getattr(spec, "tuning_id", "") or "")
    if not tuned:
        return replace(pinned, tuning_id="auto", tuning_knobs=())
    return replace(pinned, tuning_id=tuned, tuning_knobs=getattr(spec, "knobs", ()))


class PinRefused(ValueError):
    """A request that pins a ``spec_id`` (and possibly a tuning id and knobs)
    that the registry cannot honor.

    Selection never falls back to another kernel for a pinned request: the
    caller gets this, with the pinned candidate's own reason, and decides
    whether to re-sweep or retry with ``algorithm="auto"``. ``refusals`` maps
    each candidate carrying ``spec_id`` to why it refused; it is empty when no
    registered candidate carries that ``spec_id`` any more.
    """

    def __init__(self, request, spec_id: str, refusals: Mapping[str, str]):
        self.request = request
        self.spec_id = spec_id
        self.tuning_id = str(getattr(request, "tuning_id", "") or "")
        self.refusals = dict(refusals)
        if self.refusals:
            detail = "; ".join(f"{name}: {why}" for name, why in self.refusals.items())
            message = f"pinned spec_id {spec_id!r} refused the request: {detail}"
        else:
            message = f"no registered candidate has spec_id {spec_id!r}"
        super().__init__(message)


def _request_selector(request: OperatorRequest, field: str) -> str:
    value = getattr(request, field, "auto")
    if isinstance(value, str):
        stripped = value.strip().lower()
        return stripped or "auto"
    return "auto"


@dataclass(frozen=True)
class OperatorRequest:
    """Base marker for normalized framework requests.

    Concrete operator families should subclass this and return a stable,
    JSON-serializable dictionary from :meth:`normalized`. That normalized
    payload is what feeds request hashes and benchmark/cache identity.
    """

    def normalized(self) -> dict:
        return {}

    def dims(self) -> Mapping[str, int]:
        """Every gateable integer quantity, derived ones included.

        This is the vocabulary :class:`ShapeRange` and :class:`DimRelation`
        constrain. Families are free to expose quantities that are computed
        rather than stored -- attention's ``total_q``, conv's ``Ho``/``Wo`` --
        because those are what kernels actually branch on. Returning ``{}``
        means the family has not adopted capability gating yet.
        """
        return {}

    def features(self) -> frozenset[str]:
        """Optional behaviors this request needs, as a set of names.

        A candidate declares the features it can serve, so a feature the
        request needs but the candidate never declared is a rejection rather
        than a kernel that silently ignores it.
        """
        return frozenset()


class _LastRequestNormalized:
    """``request.normalized()`` of the request object asked last.

    A dispatch asks every registered candidate about one request object in
    turn, and each :meth:`Capability.check` reads the request's normalized
    payload, which a family builds with ``dataclasses.asdict``; the memo builds
    it once for all of them. Requests are frozen, so the payload of one
    request object never changes. The memo is keyed on the object, not on
    equality: two requests can compare equal (``batch=1`` and ``batch=True``)
    and still normalize differently.

    One slot, replaced as a whole, so threads that dispatch different
    requests at once only recompute a payload.
    """

    def __init__(self) -> None:
        self._last: tuple[OperatorRequest, Mapping[str, Any]] | None = None

    def __call__(self, request: OperatorRequest) -> Mapping[str, Any]:
        last = self._last
        if last is not None and last[0] is request:
            return last[1]
        normalized = request.normalized()
        self._last = (request, normalized)
        return normalized


_normalized_of = _LastRequestNormalized()


@dataclass(frozen=True)
class ShapeRange:
    """One bound, applied to a dimension or broadcast across a set of them.

    ``dims`` is a single name or a set of names sharing the bound. Conv's
    paired dimensions -- (Hi, Wi), (Y, X), (stride_h, stride_w) -- are the
    common case for the set form.
    """

    dims: str | frozenset[str]
    min: int | None = None
    max: int | None = None
    multiple_of: int | None = None
    allowed: Tuple[int, ...] | None = None

    def names(self) -> Tuple[str, ...]:
        """Sorted: a set is unordered, and messages must be reproducible."""
        if isinstance(self.dims, str):
            return (self.dims,)
        return tuple(sorted(self.dims))

    def check(self, dims: Mapping[str, int]) -> Tuple[bool, str]:
        for name in self.names():
            if name not in dims:
                return False, f"dim {name!r} not provided (have {sorted(dims)})"
            value = int(dims[name])
            if self.allowed is not None and value not in self.allowed:
                return False, f"{name}={value} not in {self.allowed}"
            if self.min is not None and value < self.min:
                return False, f"{name}={value} < min {self.min}"
            if self.max is not None and value > self.max:
                return False, f"{name}={value} > max {self.max}"
            if self.multiple_of and value % self.multiple_of:
                return False, f"{name}={value} not a multiple of {self.multiple_of}"
        return True, "ok"

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"dims": list(self.names())}
        for field in ("min", "max", "multiple_of"):
            value = getattr(self, field)
            if value is not None:
                payload[field] = value
        if self.allowed is not None:
            payload["allowed"] = list(self.allowed)
        return payload


_DIM_RELATION_OPS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "multiple_of": lambda a, b: b != 0 and a % b == 0,
}


@dataclass(frozen=True)
class DimRelation:
    """A constraint between two dimensions, or a dimension and a literal.

    Deliberately data rather than a callable: a callable could not be
    serialized into a coverage manifest, diffed across releases, or rendered
    into documentation, which is the whole point of declaring coverage.
    """

    lhs: str
    op: str
    rhs: str | int

    def __post_init__(self):
        if self.op not in _DIM_RELATION_OPS:
            raise ValueError(
                f"unknown DimRelation op {self.op!r}; "
                f"expected one of {sorted(_DIM_RELATION_OPS)}"
            )

    def check(self, dims: Mapping[str, int]) -> Tuple[bool, str]:
        for key in (self.lhs, self.rhs):
            if isinstance(key, str) and key not in dims:
                return False, f"dim {key!r} not provided (have {sorted(dims)})"
        a = int(dims[self.lhs])
        b = int(dims[self.rhs]) if isinstance(self.rhs, str) else int(self.rhs)
        if _DIM_RELATION_OPS[self.op](a, b):
            return True, "ok"
        return False, f"{self.lhs}={a} {self.op} {self.rhs}={b} violated"

    def as_dict(self) -> dict[str, Any]:
        return {"lhs": self.lhs, "op": self.op, "rhs": self.rhs}


@dataclass(frozen=True)
class Capability:
    """What a candidate was built for, as data rather than code.

    Answers coverage questions without executing a request, and serves as a
    cheap prefilter before predicates run. An empty tuple means unconstrained,
    with one exception: ``arches`` fails closed, so a capability that declares
    no architecture matches nothing. :meth:`CandidateRegistry.register` rejects
    that case up front rather than letting it surface as a silent no-match.
    ``arches`` admits a target it names or the generic target that target's
    ``arch_specs.json`` row points at (:func:`~rocke.core.arch.listed_arch_for`),
    so naming ``gfx11-generic`` covers every gfx11 processor that points there.

    Capability is a conservative *superset* of what ``_supports()`` accepts. A
    constraint it cannot express stays in the predicate; the direction that
    must never invert is capability accepting less than the predicate does.
    """

    arches: Tuple[str, ...] = ()
    dtypes: Tuple[str, ...] = ()
    layouts: Tuple[str, ...] = ()
    shapes: Tuple[ShapeRange, ...] = ()
    relations: Tuple[DimRelation, ...] = ()
    supports_features: frozenset[str] = frozenset()
    requires_features: frozenset[str] = frozenset()

    def dim_names(self) -> frozenset[str]:
        """Every dimension this capability refers to, for registration checks."""
        names = {name for rng in self.shapes for name in rng.names()}
        for relation in self.relations:
            names.add(relation.lhs)
            if isinstance(relation.rhs, str):
                names.add(relation.rhs)
        return frozenset(names)

    def check(self, request: OperatorRequest) -> Tuple[bool, str]:
        normalized = _normalized_of(request)

        def canonical(field: str) -> str:
            value = normalized.get(field, getattr(request, field, ""))
            return str(value)

        arch = canonical("arch")
        if listed_arch_for(arch, self.arches) is None:
            return False, f"arch {arch!r} not in {self.arches}"
        if self.dtypes and canonical("dtype").lower() not in self.dtypes:
            return False, f"dtype {canonical('dtype')!r} not in {self.dtypes}"
        if self.layouts and canonical("layout").upper() not in self.layouts:
            return False, f"layout {canonical('layout')!r} not in {self.layouts}"

        dims = request.dims()
        for constraint in self.shapes + self.relations:
            ok, why = constraint.check(dims)
            if not ok:
                return False, why

        features = request.features()
        missing = self.requires_features - features
        if missing:
            return False, f"requires features {sorted(missing)}"
        unsupported = features - self.supports_features
        if unsupported:
            return False, f"cannot serve features {sorted(unsupported)}"
        return True, "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "arches": list(self.arches),
            "dtypes": list(self.dtypes),
            "layouts": list(self.layouts),
            "shapes": [rng.as_dict() for rng in self.shapes],
            "relations": [rel.as_dict() for rel in self.relations],
            "supports_features": sorted(self.supports_features),
            "requires_features": sorted(self.requires_features),
        }


@dataclass(frozen=True)
class KernelId:
    """Stable identity shared by caches, manifests, benchmarks, and frameworks."""

    op: str
    family: str
    candidate: str
    algorithm: str
    spec_id: str
    arch: str
    abi_version: str
    request_hash: str
    spec_hash: str
    # Configuration identity for tuned specs (empty otherwise): the same on
    # every problem, unlike spec_hash, which names the compiled binary.
    tuning_id: str = ""

    @property
    def compile_key(self) -> str:
        """Identity of the compiled binary: arch, ABI, and spec only.

        Problem-independent by construction, so every request that selects the
        same spec shares one compile. This is the key an HSACO cache wants.
        """
        return f"{self.arch}:{self.abi_version}:{self.spec_hash}"

    @property
    def selection_key(self) -> str:
        """Identity of the routing decision, including the problem.

        Tuning records, dispatch logs, and benchmark rows index by this, since
        the request is precisely what they need to tell apart.
        """
        return (
            f"{self.op}:{self.family}:{self.candidate}:{self.arch}:"
            f"{self.algorithm}:{self.spec_id}:{self.abi_version}:"
            f"{self.request_hash}:{self.spec_hash}"
        )

    @property
    def cache_key(self) -> str:
        """Deprecated alias for :attr:`selection_key`.

        The name predates the split and reads like a compile-cache key, which
        it is not: keying a compile cache on it recompiles per shape. The value
        is unchanged from before the split so existing benchmark records stay
        comparable. New code should say which key it means.
        """
        return self.selection_key

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ProblemBinding:
    """Everything a launcher needs to run one dispatched kernel once.

    Selection answers *which* kernel; a binding answers *how to call it* for a
    concrete request: the launch geometry, the packed argument buffer, a
    numeric reference, and the roofline denominators.

    The callables take the HIP ``Runtime`` as a parameter rather than closing
    over one, so this module keeps its CPU-only import cost and a binding can
    be built, inspected, and unit-tested on a machine with no GPU. That is also
    the shape the manifest runner's problem builders already use, so an adapter
    can delegate here instead of re-deriving geometry from manifest fields.

    Some kernels add into their output instead of overwriting it (a split-K
    GEMM sums its K-slices into an f32 workspace), so a run that ``check``
    reads must start from reset outputs. :meth:`launch` is that run: it queues
    :attr:`reset_outputs`, then the kernel. A timing loop may repeat
    ``rt.launch`` (an atomic add costs the same whatever the buffer holds),
    then call :meth:`launch` once before ``check``.
    """

    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]
    make_args: Callable[[Any], Tuple[bytes, Tuple[int, ...]]]
    """``make_args(rt) -> (packed_args, device_ptrs)``; allocates and uploads."""
    check: Callable[[Any, Tuple[int, ...]], Tuple[float, int, int]]
    """``check(rt, ptrs) -> (max_abs_diff, bad_count, total)`` on the output of
    the last :meth:`launch`; a no-op returns ``(0.0, 0, total)`` when the
    binding was built without verification."""
    flop: float
    bytes_moved: float
    reset_outputs: Callable[[Any, tuple[int, ...], int], None] | None = None
    """``reset_outputs(rt, device_ptrs, stream)`` queues on ``stream`` the reset
    of every output the kernel adds into (zeroing a split-K workspace). ``None``
    when every launch overwrites its outputs."""

    def launch(
        self, rt: Any, fn: Any, args: bytes, ptrs: tuple[int, ...], *, stream: int = 0
    ) -> None:
        """Queue one run whose output ``check`` can read, on ``stream``:
        :attr:`reset_outputs`, then the kernel on :attr:`grid` / :attr:`block`
        with ``args``."""
        if self.reset_outputs is not None:
            self.reset_outputs(rt, ptrs, stream)
        rt.launch(fn, self.grid, self.block, args, stream=stream)

    def as_problem_builder(self) -> tuple:
        """Adapt to the manifest runner's positional problem-builder tuple
        (see ``rocke.run_manifest.ProblemBuilder``)."""
        return (
            self.make_args,
            self.grid,
            self.block,
            self.flop,
            self.bytes_moved,
            self.check,
            self.reset_outputs,
        )


@dataclass(frozen=True)
class TorchBinding:
    """Launch contract over caller-owned tensors.

    The name is historical. This is not a Torch type: it never imports Torch,
    and ``launch`` closes over tensors the caller already holds. Distinct from
    :class:`ProblemBinding`, which allocates HIP buffers. Used by attention
    tensor harnesses and graph capture.
    """

    launch: Callable[..., Any]
    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]


@dataclass(frozen=True)
class KernelCandidate:
    """One selectable implementation family for an operator request."""

    name: str
    family: str
    algorithm: str
    spec_id: str
    abi_version: str
    priority: int
    _supports: Callable[[OperatorRequest], Tuple[bool, str]]
    """The residual predicate: everything ``capability`` cannot express as data.

    Underscored because it is not a complete eligibility answer and calling it
    alone silently skips the arch and dtype gates that moved into
    ``capability``. :meth:`admits` is the public verdict; a bare ``_supports``
    call at a non-registry call site should read as the violation it is.
    """

    select_spec: Callable[[OperatorRequest], Any]
    signature: Callable[[Any], Sequence[dict]]
    grid: Callable[[Any, OperatorRequest], Tuple[int, int, int]]
    block: Callable[[Any], Tuple[int, int, int]]
    sweep_space: Callable[[OperatorRequest], Sequence[Any]]
    capability: Capability | None = None
    """Declared coverage. Required by :meth:`CandidateRegistry.register`.

    Still typed optional so a candidate can be constructed and inspected
    standalone in a test, but a registry will not accept ``None``: an
    undeclared candidate is invisible to ``for_arch`` and ``coverage``, and
    answering "what runs on gfx1250?" has to stay a lookup rather than a probe.
    """

    build: Callable[[Any, str], Any] | None = None
    """``build(spec, arch) -> KernelDef``; the candidate's real IR builder.

    Typed loosely because ``KernelDef`` lives in :mod:`rocke.core` and importing
    it here would drag the IR layer into every dispatch import. What matters is
    the contract: the spec ``select_spec`` returns is exactly what this accepts,
    so a selection can be compiled without a per-family call site.
    """

    bind: Callable[[Any, bool], ProblemBinding] | None = None
    """``bind(result, verify) -> ProblemBinding``; optional.

    Optional because a candidate is useful for selection alone, and the
    families differ in how much host-side setup they need. Where it is
    provided it is the single definition of the launch contract: the geometry
    it reports comes from this candidate's own ``grid``/``block``, so a runner
    cannot drift from the dispatcher the way a hand-written adapter can.
    """

    bind_torch: Callable[..., TorchBinding] | None = None
    """``bind_torch(request, spec, tensors, **kwargs) -> TorchBinding``; optional.

    Second substrate for families whose benches already hold torch tensors.
    Must not import Torch at module load; the callable may import it lazily.
    """

    opt_in: bool = False
    """When true, ``supported`` and ``select`` ignore this candidate for
    ``algorithm='auto'``. Sweeps still see it through ``include_opt_in``.
    """

    sample_space: Callable[[OperatorRequest, int, int], Iterable[Any]] | None = None
    """``sample_space(request, n, seed)`` draws up to ``n`` distinct legal specs.

    For candidates whose ``sweep_space`` is too large to walk. Without it a
    sampled sweep falls back to the full ``sweep_space``.
    """

    def built(self, spec: Any, arch: str) -> Any:
        """Build this candidate's IR for ``spec`` on ``arch``."""
        if self.build is None:
            raise NotImplementedError(
                f"candidate {self.name!r} ({self.family}) declares no build(); "
                "it can be selected but not compiled through the generic "
                "path. Point build at its real builder to close that gap."
            )
        return self.build(spec, arch)

    def bound(self, result: Any, *, verify: bool = False) -> ProblemBinding:
        """Bind ``result`` to a runnable problem, or explain what is missing."""
        if self.bind is None:
            raise NotImplementedError(
                f"candidate {self.name!r} ({self.family}) declares no bind(); "
                "it can be selected but not launched through the generic "
                "runner. Give it a bind to close that gap."
            )
        return self.bind(result, verify)

    def bound_torch(
        self, request: OperatorRequest, spec: Any, tensors: Mapping[str, Any], **kwargs
    ) -> TorchBinding:
        """Bind ``spec`` to caller-owned tensors, or explain what is missing."""
        if self.bind_torch is None:
            raise NotImplementedError(
                f"candidate {self.name!r} ({self.family}) declares no bind_torch(); "
                "it can be selected but not launched through a torch harness. "
                "Give it a bind_torch returning a TorchBinding to close that gap."
            )
        return self.bind_torch(request, spec, tensors, **kwargs)

    def admits(self, request: OperatorRequest) -> Tuple[bool, str]:
        """Full eligibility verdict: capability prefilter, then predicate.

        The only eligibility question a caller should ask. Registered
        candidates keep their arch and dtype gates in ``capability``, so
        ``_supports`` carries only the residual checks and is not a complete
        answer on its own -- an RDNA-only WMMA candidate's predicate happily
        accepts a CDNA target, because rule 1 of ARCHITECTURE.md 6.2 removed
        the arch check it used to duplicate.
        """
        if self.capability is not None:
            ok, why = self.capability.check(request)
            if not ok:
                return False, f"capability: {why}"
        return self._supports(request)


@runtime_checkable
class PinnableRequest(Protocol):
    """What the shared selector/identity helpers actually read off a request.

    ``OperatorRequest`` declares only :meth:`normalized`, but
    :func:`selector_matches` and :func:`make_kernel_id` also read ``algorithm``,
    ``spec_id`` and ``arch``. While each family owned a private copy of those
    helpers, the annotation was that family's concrete request type and the
    requirement was stated where it was used. Hoisting made the consumers
    shared, which left the contract stated nowhere -- a new family learns it
    from an ``AttributeError`` at first dispatch.

    A Protocol rather than base-class fields because the fields cannot go on the
    frozen base: every family declares ``arch`` WITHOUT a default, and a
    defaulted inherited field in front of it is a ``TypeError`` at class
    creation ("non-default argument 'arch' follows default argument").

    Structural, so no family has to inherit anything: a request that carries the
    three attributes satisfies it.
    """

    arch: str
    algorithm: str
    spec_id: str

    def normalized(self) -> dict: ...


def normalize_selector(value: str) -> str:
    """Normalize an algorithm or spec-id selector for matching and identity."""
    return value.strip().lower()


def selector_matches(
    request: PinnableRequest, candidate: KernelCandidate
) -> Tuple[bool, str]:
    """Match an explicit ``algorithm``/``spec_id`` pin against one candidate.

    ``"auto"`` (the default on every family request) matches any candidate; a
    set value must equal the candidate's. Shared by every operator family so the
    pin semantics cannot drift between them.

    Both fields are read directly, not via ``getattr`` with a default, and
    ``.strip()`` is called on the attribute itself rather than on ``str(...)``:
    a request whose pin is missing OR not a string is a family wiring bug, and
    it should raise here as it did when each family had its own copy. Wrapping
    in ``str()`` would turn ``None`` into ``"none"`` and reject every candidate
    instead, so the caller sees "no candidate supports request" -- a routing
    failure pointing at the registry rather than at their malformed request.
    Defaulting to ``"auto"`` is the same mistake one step worse: a pin silently
    ignored.
    """
    algorithm = normalize_selector(request.algorithm)
    spec_id = normalize_selector(request.spec_id)
    # Both sides normalized, as select() compares them: a spec_id with an
    # upper-case character (a %-escape in a lossless label) still matches
    # its own pin.
    if algorithm not in ("auto", normalize_selector(candidate.algorithm)):
        return (
            False,
            f"request algorithm {request.algorithm!r} != {candidate.algorithm!r}",
        )
    if spec_id not in ("auto", normalize_selector(candidate.spec_id)):
        return False, f"request spec_id {request.spec_id!r} != {candidate.spec_id!r}"
    return True, "ok"


def make_kernel_id(
    request: PinnableRequest, candidate: KernelCandidate, spec: Any, *, op: str
) -> KernelId:
    """The stable identity shared by caches/manifests/benchmarks for one pick.

    Identical across families except the operator name ``op``; the family is
    taken from the candidate and the request/spec hashes from their normalized
    forms, so a family cannot hash a pick differently from its peers.
    """
    return KernelId(
        op=op,
        family=candidate.family,
        candidate=candidate.name,
        algorithm=candidate.algorithm,
        spec_id=candidate.spec_id,
        arch=request.arch,
        abi_version=candidate.abi_version,
        request_hash=stable_json_hash(request.normalized(), n=16),
        spec_hash=stable_json_hash(_spec_payload(spec), n=16),
        tuning_id=str(getattr(spec, "tuning_id", "") or ""),
    )


def make_dispatch_result(
    request: OperatorRequest,
    candidate: KernelCandidate,
    spec: Any,
    *,
    kernel_id: KernelId,
    headline: str,
) -> DispatchResult:
    """One :class:`DispatchResult`, with the explanation every family shares."""
    explanation = [
        headline,
        f"algorithm={candidate.algorithm}",
        f"spec_id={candidate.spec_id}",
    ]
    if kernel_id.tuning_id:
        explanation.append(f"tuning_id={kernel_id.tuning_id}")
    explanation += [
        f"spec_hash={kernel_id.spec_hash}",
        f"request_hash={kernel_id.request_hash}",
    ]
    return DispatchResult(
        request=request,
        candidate=candidate,
        spec=spec,
        kernel_id=kernel_id,
        grid=candidate.grid(spec, request),
        block=candidate.block(spec),
        signature=tuple(candidate.signature(spec)),
        explanation=tuple(explanation),
    )


Ranker = Callable[
    [OperatorRequest, Sequence[KernelCandidate]], Sequence[KernelCandidate]
]


class CandidateRegistry:
    """Simple in-process candidate registry.

    Mirrors the CK dispatcher shape at Python scale: candidates are registered
    once, then filtered by support predicates and selected by explicit
    ``algorithm`` / ``spec_id`` request fields or by priority for ``auto``.
    """

    RESULT_CACHE_CAPACITY = 1024
    """How many results :meth:`cached_dispatch` keeps per registry. A miss on a
    full cache empties it, so a caller that never repeats a request cannot grow
    it."""

    def __init__(
        self,
        family: str,
        *,
        dim_vocabulary: Iterable[str] | None = None,
        require_build: bool = False,
        require_binding: bool = False,
        require_torch_binding: bool = False,
    ) -> None:
        self.family = family
        self.dim_vocabulary = (
            None if dim_vocabulary is None else frozenset(dim_vocabulary)
        )
        self.require_build = require_build
        """Whether this family refuses to register a candidate it cannot build.

        Separate from ``require_binding`` because the two are reachable at
        different times: building needs only a spec and a builder, which every
        platform family already has, while binding additionally needs a
        declared args signature and launch geometry.
        """
        self.require_binding = require_binding
        """Whether this family refuses to register a candidate it cannot launch.

        A per-family ratchet rather than a global rule, because ``bind`` is
        executable behavior and not, like ``capability``, a declaration that is
        always available to make. A family turns this on once it has backfilled
        its candidates; from then on a new candidate cannot rejoin the
        unlaunchable set by omission. See ARCHITECTURE.md 5.2.
        """
        self.require_torch_binding = require_torch_binding
        """Whether this family refuses candidates that cannot bind torch tensors."""
        self._candidates = {}
        self._results: dict[Any, DispatchResult] = {}

    def register(self, candidate: KernelCandidate) -> None:
        if candidate.name in self._candidates:
            raise ValueError(f"duplicate candidate {candidate.name!r}")
        if candidate.family != self.family:
            raise ValueError(
                f"candidate family {candidate.family!r} != registry {self.family!r}"
            )
        self._validate_capability(candidate)
        self._validate_build(candidate)
        self._validate_binding(candidate)
        self._validate_torch_binding(candidate)
        self._candidates[candidate.name] = candidate
        # A new candidate can outrank the winner of any request already served.
        self._results.clear()

    def _validate_build(self, candidate: KernelCandidate) -> None:
        if self.require_build and candidate.build is None:
            raise ValueError(
                f"{candidate.name!r} declares no build, and family "
                f"{self.family!r} requires one: a candidate this family "
                "registers must be compilable, not merely selectable. Point "
                "build at the builder whose spec type select_spec returns."
            )

    def _validate_binding(self, candidate: KernelCandidate) -> None:
        if self.require_binding and candidate.bind is None:
            raise ValueError(
                f"{candidate.name!r} declares no bind, and family "
                f"{self.family!r} requires one: every candidate it registers "
                "must be launchable, not merely selectable. Give it a bind "
                "returning a ProblemBinding (see ARCHITECTURE.md 7.5), or if "
                "this candidate genuinely cannot be launched, that is a reason "
                "not to register it here."
            )

    def _validate_torch_binding(self, candidate: KernelCandidate) -> None:
        if self.require_torch_binding and candidate.bind_torch is None:
            raise ValueError(
                f"{candidate.name!r} declares no bind_torch, and family "
                f"{self.family!r} requires one: every candidate it registers "
                "must bind caller-owned tensors. Give it a bind_torch returning "
                "a TorchBinding, or do not register it on this execution registry."
            )

    def _validate_capability(self, candidate: KernelCandidate) -> None:
        """Reject a capability that cannot mean what its author intended.

        These fire at import time, which is the point: a candidate with no arch
        gate or a misspelled dimension name would otherwise sit dormant until
        some request happened to reach it.
        """
        capability = candidate.capability
        if capability is None:
            raise ValueError(
                f"{candidate.name!r} declares no capability; every registered "
                "candidate must say what it covers (see ARCHITECTURE.md 5.1)"
            )
        if not capability.arches:
            raise ValueError(
                f"{candidate.name!r} declares no arch coverage; set "
                "arches=(...) (see ARCHITECTURE.md 5.1)"
            )
        unknown_arches = set(capability.arches) - set(known_arches())
        if unknown_arches:
            raise ValueError(
                f"{candidate.name!r} declares unknown arches "
                f"{sorted(unknown_arches)}"
            )
        if self.dim_vocabulary is None:
            return
        unknown_dims = capability.dim_names() - self.dim_vocabulary
        if unknown_dims:
            raise ValueError(
                f"{candidate.name!r} constrains unknown dims "
                f"{sorted(unknown_dims)}; {self.family} provides "
                f"{sorted(self.dim_vocabulary)}"
            )

    def candidates(self) -> Tuple[KernelCandidate, ...]:
        return tuple(
            sorted(self._candidates.values(), key=lambda c: (c.priority, c.name))
        )

    def get(self, name: str) -> KernelCandidate:
        """Return the candidate registered under ``name``.

        Raises ``ValueError`` naming the registered candidates, because the
        usual cause is a stale or misspelled identifier and the fix is knowing
        what was available instead.
        """
        try:
            return self._candidates[name]
        except KeyError:
            raise ValueError(
                f"unknown candidate {name!r}; registered: {sorted(self._candidates)}"
            ) from None

    def resolve(self, kernel_id: KernelId) -> KernelCandidate:
        """Return the candidate a previously issued ``kernel_id`` names.

        The ABI check is what makes a persisted tuning result safe to replay: an
        id minted by an older build fails loudly here instead of binding to a
        candidate whose kernarg layout has changed underneath it.
        """
        candidate = self.get(kernel_id.candidate)
        if candidate.abi_version != kernel_id.abi_version:
            raise ValueError(
                f"ABI mismatch for {kernel_id.candidate!r}: id has "
                f"{kernel_id.abi_version}, registry has {candidate.abi_version}"
            )
        return candidate

    def coverage(self) -> dict[str, Any]:
        """Return a JSON-serializable manifest of what this registry holds.

        Answers "what is dispatchable?" without a request, so CI can diff the
        surface instead of reading source. Ordering follows :meth:`candidates`,
        so the manifest is stable across processes.
        """
        candidates = self.candidates()
        return {
            "family": self.family,
            "requires_build": self.require_build,
            "requires_binding": self.require_binding,
            "requires_torch_binding": self.require_torch_binding,
            "opt_in_candidates": sum(1 for c in candidates if c.opt_in),
            "candidates": [
                {
                    "name": c.name,
                    "algorithm": c.algorithm,
                    "spec_id": c.spec_id,
                    "abi_version": c.abi_version,
                    "priority": c.priority,
                    # Whether this candidate can be compiled and launched, not
                    # just chosen. Queryable for the same reason coverage is:
                    # "can I run this?" should be a lookup, not a call that
                    # might raise.
                    "buildable": c.build is not None,
                    "bindable": c.bind is not None,
                    "torch_bindable": c.bind_torch is not None,
                    "opt_in": c.opt_in,
                    "capability": (
                        None if c.capability is None else c.capability.as_dict()
                    ),
                }
                for c in candidates
            ],
        }

    def for_arch(self, arch: str) -> Tuple[KernelCandidate, ...]:
        """Return the candidates declaring ``arch`` or the generic target its
        row points at, without needing a request.

        A candidate that has not declared a capability is excluded: it has made
        no claim about ``arch``, and guessing one from its predicate would
        require a request, which is exactly what this avoids.
        """
        return tuple(
            c
            for c in self.candidates()
            if c.capability is not None
            and listed_arch_for(arch, c.capability.arches) is not None
        )

    def _auto_visible(
        self, request: OperatorRequest, candidate: KernelCandidate
    ) -> bool:
        """Opt-in candidates stay out of production auto selection.

        An explicit ``algorithm`` pin equal to the candidate's algorithm still
        sees them, so a sweep or a replay can select one by name.
        """
        if not candidate.opt_in:
            return True
        algorithm = _request_selector(request, "algorithm")
        return algorithm == candidate.algorithm.strip().lower()

    def supported(self, request: OperatorRequest) -> Tuple[KernelCandidate, ...]:
        return tuple(
            c
            for c in self.candidates()
            if self._auto_visible(request, c) and c.admits(request)[0]
        )

    def iter_combos(
        self,
        request: OperatorRequest,
        *,
        candidate_prefix: str = "",
        include_opt_in: bool = True,
        selector_ok: Callable[[OperatorRequest, KernelCandidate], bool] | None = None,
        spec_id_alias: Callable[[OperatorRequest, KernelCandidate], bool] | None = None,
        sample: int = 0,
        seed: int = 0,
    ) -> Iterable[Tuple[KernelCandidate, Any]]:
        """Yield each ``(candidate, spec)`` that can launch ``request``.

        Unlike :meth:`supported`, this is the sweep primitive: it walks the
        full registry, probes opt-in candidates by pinning each candidate's
        own ``algorithm`` / ``spec_id``, and expands ``candidate.sweep_space``.
        Production :meth:`select` is unchanged and still never sees an opt-in
        candidate under ``algorithm='auto'``.

        ``sample > 0`` draws up to that many specs per candidate through
        ``candidate.sample_space`` (seeded by ``seed``) instead of the full
        ``sweep_space``.

        Pin matching always goes through :func:`selector_matches`. ``selector_ok``
        adds a further constraint; it does not replace the pin. ``spec_id_alias``
        is the only relaxation, used when one family id should admit several
        concrete ``spec_id`` values.
        """
        for candidate in self.candidates():
            if candidate_prefix and not candidate.name.startswith(candidate_prefix):
                continue
            if candidate.opt_in and not include_opt_in:
                continue
            capability = candidate.capability
            arch = getattr(request, "arch", "")
            if (
                capability is not None
                and arch
                and listed_arch_for(arch, capability.arches) is None
            ):
                continue
            pinned, _why = selector_matches(request, candidate)
            if not pinned and spec_id_alias is not None:
                algorithm = normalize_selector(request.algorithm)
                if algorithm in ("auto", candidate.algorithm) and spec_id_alias(
                    request, candidate
                ):
                    pinned = True
            if not pinned:
                continue
            if selector_ok is not None and not selector_ok(request, candidate):
                continue
            probe = opt_in_probe(request, candidate) if include_opt_in else request
            ok, _why = candidate.admits(probe)
            if not ok:
                continue
            if sample > 0 and candidate.sample_space is not None:
                specs = candidate.sample_space(probe, int(sample), int(seed))
            else:
                specs = candidate.sweep_space(probe)
            yielded = False
            for spec in specs:
                yielded = True
                yield candidate, spec
            if not yielded:
                yield candidate, candidate.select_spec(probe)

    def combos(
        self,
        request: OperatorRequest,
        *,
        candidate_prefix: str = "",
        include_opt_in: bool = True,
        selector_ok: Callable[[OperatorRequest, KernelCandidate], bool] | None = None,
        spec_id_alias: Callable[[OperatorRequest, KernelCandidate], bool] | None = None,
    ) -> Tuple[Tuple[KernelCandidate, Any], ...]:
        """Materialized :meth:`iter_combos` for callers that need a sequence."""
        return tuple(
            self.iter_combos(
                request,
                candidate_prefix=candidate_prefix,
                include_opt_in=include_opt_in,
                selector_ok=selector_ok,
                spec_id_alias=spec_id_alias,
            )
        )

    def sweep_space(
        self,
        request: OperatorRequest,
        *,
        candidate_prefix: str = "",
        include_opt_in: bool = True,
        selector_ok: Callable[[OperatorRequest, KernelCandidate], bool] | None = None,
        spec_id_alias: Callable[[OperatorRequest, KernelCandidate], bool] | None = None,
        spec_key: Callable[[Any], str] | None = None,
        spec_filter: Callable[[Any], bool] | None = None,
    ) -> Tuple[Any, ...]:
        """Deduped specs from :meth:`combos`.

        Production auto-dispatch does not call this. Family wrappers keep their
        request-error short-circuit and any spec-key tighter than
        :func:`spec_identity`.
        """
        key = spec_key or spec_identity
        specs: list[Any] = []
        seen: set[str] = set()
        for _candidate, spec in self.combos(
            request,
            candidate_prefix=candidate_prefix,
            include_opt_in=include_opt_in,
            selector_ok=selector_ok,
            spec_id_alias=spec_id_alias,
        ):
            if spec_filter is not None and not spec_filter(spec):
                continue
            identity = key(spec)
            if identity not in seen:
                seen.add(identity)
                specs.append(spec)
        return tuple(specs)

    def iter_dispatch_all(
        self,
        request: OperatorRequest,
        *,
        kernel_id: Callable[[OperatorRequest, KernelCandidate, Any], KernelId],
        candidate_prefix: str = "",
        include_opt_in: bool = True,
        selector_ok: Callable[[OperatorRequest, KernelCandidate], bool] | None = None,
        spec_id_alias: Callable[[OperatorRequest, KernelCandidate], bool] | None = None,
        spec_filter: Callable[[Any], bool] | None = None,
        sample: int = 0,
        seed: int = 0,
        pin_request: (
            Callable[[OperatorRequest, KernelCandidate, Any], OperatorRequest] | None
        ) = None,
    ) -> Iterable[DispatchResult]:
        """One :class:`DispatchResult` per :meth:`iter_combos` entry.

        The documented autotune primitive: every eligible kernel, including
        opt-in candidates and each candidate's ``sweep_space`` variants, as an
        independently buildable/launchable result. Does not rank or collapse.

        Each result's request is pinned to its spec (:func:`pin_to_spec` unless
        ``pin_request`` overrides it), so the stored request reselects what ran
        and ``request_hash`` tells configurations apart.
        """
        if pin_request is None:
            pin_request = pin_to_spec
        for candidate, spec in self.iter_combos(
            request,
            candidate_prefix=candidate_prefix,
            include_opt_in=include_opt_in,
            selector_ok=selector_ok,
            spec_id_alias=spec_id_alias,
            sample=sample,
            seed=seed,
        ):
            if spec_filter is not None and not spec_filter(spec):
                continue
            probe = pin_request(request, candidate, spec) if include_opt_in else request
            yield make_dispatch_result(
                probe,
                candidate,
                spec,
                kernel_id=kernel_id(probe, candidate, spec),
                headline=(
                    f"sweep {candidate.name} ({candidate.algorithm}) on "
                    f"{getattr(request, 'arch', '')}"
                ),
            )

    def dispatch_all(
        self, request: OperatorRequest, **kwargs
    ) -> Tuple[DispatchResult, ...]:
        """Materialized :meth:`iter_dispatch_all`."""
        return tuple(self.iter_dispatch_all(request, **kwargs))

    def select(
        self, request: OperatorRequest, *, ranker: Ranker | None = None
    ) -> KernelCandidate:
        supported = self.supported(request)
        if supported:
            ranked = (
                tuple(ranker(request, supported)) if ranker is not None else supported
            )
            if not ranked:
                raise ValueError("ranker returned no candidates")
            ranked_names = {c.name for c in supported}
            for candidate in ranked:
                if candidate.name not in ranked_names:
                    raise ValueError(
                        f"ranker returned unsupported candidate {candidate.name!r}"
                    )
            return ranked[0]
        spec_id = _request_selector(request, "spec_id")
        if spec_id != "auto":
            named = [
                c for c in self.candidates() if normalize_selector(c.spec_id) == spec_id
            ]
            refusals = {c.name: c.admits(request)[1] for c in named}
            raise PinRefused(request, spec_id, refusals)
        reasons = []
        for candidate in self.candidates():
            ok, why = candidate.admits(request)
            if not ok:
                reasons.append(f"{candidate.name}: {why}")
        joined = "; ".join(reasons) if reasons else "no candidates registered"
        raise ValueError(f"no candidate supports request: {joined}")

    def cached_dispatch(
        self,
        request: OperatorRequest,
        dispatch: Callable[[Any, Ranker | None], DispatchResult],
        *,
        ranker: Ranker | None = None,
        context: Hashable = None,
    ) -> DispatchResult:
        """``dispatch(request, ranker)``, computed once per equal request.

        The seam a family's production ``dispatch_<family>`` runs its selection
        through, so that repeating a request does not run every candidate's
        predicate, build the spec and hash it again. ``dispatch`` is the
        family's own selection over this registry: :meth:`select`, then
        ``select_spec``, the kernel id and the result.

        A result is reused only where it cannot differ from a fresh one:

        * the key is ``(dispatch, context, request)``. ``context`` carries what
          the family's selection reads besides the request and this registry
          (an environment override, say). A family whose selection reads
          something it cannot put there -- a device query -- must not go
          through this method;
        * with a ``ranker`` nothing is looked up or stored: a ranker is caller
          policy, and two rankers cannot be compared;
        * a request (or ``context``) that does not hash is dispatched directly;
        * a ``dispatch`` that raises stores nothing, so a refusal is derived
          again, with its reasons, on every call;
        * :meth:`register` drops every stored result.

        Equal requests get the same :class:`DispatchResult` object, whose
        ``request`` is the first of them. The result and everything it holds
        (``spec``, the ``signature`` dicts) are shared and must be treated as
        read-only.
        """
        if ranker is not None:
            return dispatch(request, ranker)
        key = (dispatch, context, request)
        try:
            result = self._results.get(key)
        except TypeError:
            return dispatch(request, None)
        if result is None:
            result = dispatch(request, None)
            if len(self._results) >= self.RESULT_CACHE_CAPACITY:
                self._results.clear()
            self._results[key] = result
        return result

    def extend(self, candidates: Iterable[KernelCandidate]) -> None:
        for candidate in candidates:
            self.register(candidate)


@dataclass(frozen=True)
class DispatchResult:
    """Dispatcher answer for one request."""

    request: OperatorRequest
    candidate: KernelCandidate
    spec: Any
    kernel_id: KernelId
    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]
    signature: Tuple[dict, ...]
    explanation: Tuple[str, ...]

    def build(self) -> Any:
        """Build the IR for this selection.

        ``dispatch_gemm_fp16(req).build()`` replaces the per-family
        ``build_kernel(result)`` call sites, so "compile whatever dispatch
        chose" can be written once over ``dispatch_*_all``.
        """
        return self.candidate.built(self.spec, self.request.arch)

    def bind(self, *, verify: bool = False) -> ProblemBinding:
        """Turn this selection into a runnable problem.

        The call site for anything that wants to execute what the dispatcher
        chose: ``dispatch_gemm_fp16(req).bind(verify=True)``.
        """
        return self.candidate.bound(self, verify=verify)

    def bind_torch(self, tensors: Mapping[str, Any], **kwargs) -> TorchBinding:
        """Bind this selection to caller-owned tensors."""
        return self.candidate.bound_torch(self.request, self.spec, tensors, **kwargs)
