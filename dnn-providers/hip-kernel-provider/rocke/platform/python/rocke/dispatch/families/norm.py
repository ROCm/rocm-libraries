# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Normalization (layernorm / rmsnorm) dispatcher family.

Worked implementation mirroring :mod:`rocke.dispatch.gemm.bf16_rcr`. Two
``kind`` values are supported: ``rmsnorm`` (backed by
:mod:`rocke.instances.common.rmsnorm2d`) and ``layernorm`` (backed by
:mod:`rocke.instances.common.layernorm2d`).

Norm kernels are NOT MMA-bound: each launches one CTA per row and uses an
LDS-tree reduction, so the support predicate is occupancy / vector-width driven
(``validate_io`` + LDS-capacity + max-threads-per-block from
:class:`rocke.core.arch.ArchTarget`) rather than a GEMM tile/atom check. The
instances' own ``is_valid_spec`` is the source of truth for that predicate; this
family wraps it.

These kernels are arch agnostic (they run on both CDNA and RDNA, at both wave
sizes), so every candidate declares every known target and the narrowing is done
by the per-arch LDS / thread checks the instance validators already encode.

Selection: a request carries ``(rows, cols)``. ``cols`` is the per-row width
``N``; ``n_per_block`` is fixed to ``cols`` (one CTA spans the whole row). The
candidate set is the cross product of block_size and vec; ``auto`` picks the
highest-priority candidate whose ``is_valid_spec`` accepts the request on the
target arch.

Priority order (see :data:`_VEC_PRIORITY` / :data:`_BLOCK_SIZE_PRIORITY`):
widest ``vec`` first, then ``block_size`` in sweet-spot order
``256, 128, 512, 64, 1024``. This replaced a "largest block_size first, then
widest vec" rule that measured worse across a range of representative shapes
(both kinds, both dtypes, small to large rows/cols): a full-occupancy CTA
(``block_size=1024``) consistently loses to a narrower one, because the extra
LDS a bigger block's Welford buffers need lowers the number of CTAs resident
per CU. ``block_size=256``/``128`` won or tied-within-noise everywhere tested;
the previous rule's own pick (``block_size=1024`` or the largest legal size)
was never the fastest candidate measured and was not consistently competitive
across the measured shapes. ``block_size=64`` alone is not a safe replacement
either, hence the explicit sweet-spot order rather than "smallest first".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence, Tuple

from ...core.arch import ArchTarget, arches_with_own_facts
from ...instances.common import layernorm2d as _ln
from ...instances.common import rmsnorm2d as _rms
from ..core import (
    Capability,
    CandidateRegistry,
    DispatchResult,
    KernelCandidate,
    KernelId,
    OperatorRequest,
    Ranker,
    stable_json_hash,
    selector_matches,
)

_FAMILY = "norm2d"
NORM_ABI_VERSION = "hipkg-norm2d/v1"

# Allowed knob grids, mirroring IOSpecRule's allowed_block_sizes / allowed_vecs.
_BLOCK_SIZES = (1024, 512, 256, 128, 64)
_VECS = (8, 4, 2)
_KINDS = ("rmsnorm", "layernorm")

# Static selection priority: lower wins. Vec dominates (wider vector loads
# consistently measured faster or tied); within a vec tier, block_size is
# ordered by measured sweet spot rather than monotonically by size -- see the
# module docstring for the measurements this replaced.
_VEC_PRIORITY = {8: 0, 4: 1, 2: 2}
_BLOCK_SIZE_PRIORITY = {256: 0, 128: 1, 512: 2, 64: 3, 1024: 4}


@dataclass(frozen=True)
class NormRequest(OperatorRequest):
    """Normalized row-wise normalization request (layernorm / rmsnorm)."""

    rows: int
    cols: int
    arch: str
    kind: str = "rmsnorm"  # "rmsnorm" | "layernorm"
    op: str = "norm"
    dtype: str = "fp16"
    algorithm: str = "auto"
    spec_id: str = "auto"

    def normalized(self) -> dict:
        d = asdict(self)
        d["dtype"] = _norm_dtype(self.dtype)
        d["kind"] = self.kind.lower()
        return d

    def dims(self) -> dict[str, int]:
        return {"rows": int(self.rows), "cols": int(self.cols)}


NORM_DIM_VOCABULARY = ("rows", "cols")

# Norm kernels are genuinely portable: they derive ``wave_size`` from the target
# and use an LDS-tree reduction rather than an MMA atom, so one candidate serves
# both wave sizes. This is the documented exception to the wave-size consistency
# invariant, which exists to catch MMA kernels that bake a wave size into their
# geometry. The per-arch LDS / max-threads checks in the instance validators are
# what actually narrow this list per request. Each generic target stands for the
# processors whose rows point at it (``listed_arch_for``), so listing them again
# would only build the generic's kernels once more per member.
_NORM_ARCHES = arches_with_own_facts()


_I32_MAX = 2**31 - 1


def _norm_dtype(dtype: str) -> str:
    d = dtype.lower()
    if d == "fp16":
        return "f16"
    return d


def _request_errors(req: OperatorRequest) -> list[str]:
    if not isinstance(req, NormRequest):
        return [f"expected NormRequest, got {type(req).__name__}"]
    errors: list[str] = []
    if req.op != "norm":
        errors.append(f"unsupported op {req.op!r}")
    for field in ("rows", "cols"):
        if int(getattr(req, field)) <= 0:
            errors.append(f"{field} must be positive")
    elements = int(req.rows) * int(req.cols)
    if elements > _I32_MAX:
        # Every address the norm kernels compute is i32 (dynamic layernorm2d
        # included): past this the element index wraps onto the wrong rows.
        errors.append(f"rows*cols {elements} > 2**31-1; i32 addressing would wrap")
    if req.kind.lower() not in _KINDS:
        errors.append(f"unsupported norm kind {req.kind!r}; one of {_KINDS}")
    if _norm_dtype(req.dtype) not in ("f16", "bf16"):
        errors.append(f"unsupported dtype {req.dtype!r}; f16/bf16 only")
    try:
        ArchTarget.from_gfx(req.arch)
    except KeyError as e:
        errors.append(str(e))
    return errors


def _make_spec(req: NormRequest, *, block_size: int, vec: int, dynamic: bool = False):
    """Build the instance spec for one (kind, block_size, vec[, dynamic])
    candidate.

    A dynamic (layernorm-only) spec reads the row width at run time, so its
    ``n_per_block`` is a placeholder: ``block_size * vec``, the smallest legal
    value (the dynamic kernel body never uses it as a ceiling on ``cols``;
    see ``_build_layernorm2d_dynamic``).
    """
    dtype = _norm_dtype(req.dtype)
    wave = ArchTarget.from_gfx(req.arch).wave_size
    if dynamic:
        return _ln.LayerNorm2DSpec(
            n_per_block=block_size * vec,
            block_size=block_size,
            vec=vec,
            dtype=dtype,
            wave_size=wave,
            dynamic=True,
        )
    if req.kind.lower() == "rmsnorm":
        return _rms.RMSNorm2DSpec(
            n_per_block=int(req.cols),
            block_size=block_size,
            vec=vec,
            dtype=dtype,
            wave_size=wave,
        )
    return _ln.LayerNorm2DSpec(
        n_per_block=int(req.cols),
        block_size=block_size,
        vec=vec,
        dtype=dtype,
        wave_size=wave,
    )


def _is_valid(req: NormRequest, spec) -> Tuple[bool, str]:
    if req.kind.lower() == "rmsnorm":
        return _rms.is_valid_spec(spec, arch=req.arch)
    return _ln.is_valid_spec(spec, arch=req.arch)


def _make_candidate(
    *, kind: str, block_size: int, vec: int, priority: int, dynamic: bool = False
) -> KernelCandidate:
    dyn = "dyn_" if dynamic else ""
    spec_id = f"{kind}_{dyn}b{block_size}_v{vec}"
    name = f"norm2d_{spec_id}"

    def support(req: OperatorRequest) -> Tuple[bool, str]:
        errors = _request_errors(req)
        if errors:
            return False, "; ".join(errors)
        assert isinstance(req, NormRequest)
        if req.kind.lower() != kind:
            return False, f"candidate kind {kind!r} != request kind {req.kind!r}"
        ok, why = selector_matches(req, candidate)
        if not ok:
            return False, why
        spec = _make_spec(req, block_size=block_size, vec=vec, dynamic=dynamic)
        return _is_valid(req, spec)

    def select(req: OperatorRequest):
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"{name} does not support request: {why}")
        assert isinstance(req, NormRequest)
        return _make_spec(req, block_size=block_size, vec=vec, dynamic=dynamic)

    candidate = KernelCandidate(
        name=name,
        family=_FAMILY,
        algorithm=kind,
        spec_id=spec_id,
        abi_version=NORM_ABI_VERSION,
        priority=priority,
        capability=Capability(arches=_NORM_ARCHES, dtypes=("f16", "bf16")),
        _supports=support,
        select_spec=select,
        signature=lambda _spec: (),
        grid=_grid,
        block=lambda spec: (int(spec.block_size), 1, 1),
        sweep_space=lambda req: (select(req),) if candidate.admits(req)[0] else (),
        build=_build,
        # A dynamic candidate is opt_in: never selected under
        # algorithm='auto' unless a caller pins both its algorithm and its
        # spec_id, but visible to combos()/sweep_space().
        opt_in=dynamic,
    )
    return candidate


def _build(spec, _arch: str):
    """Both norm builders take only a spec.

    Norm derives its wave size from the spec rather than the target, which is
    the same property that lets one candidate declare every arch (section 10),
    so there is no arch to pass down.
    """
    if isinstance(spec, _rms.RMSNorm2DSpec):
        return _rms.build_rmsnorm2d(spec)
    return _ln.build_layernorm2d(spec)


def _grid(spec, req: OperatorRequest) -> Tuple[int, int, int]:
    # One CTA per row.
    assert isinstance(req, NormRequest)
    return (int(req.rows), 1, 1)


def _candidate_priority(*, block_size: int, vec: int) -> int:
    """Lower wins. Vec tier dominates; see module docstring for the
    measurements behind this order and :data:`_VEC_PRIORITY` /
    :data:`_BLOCK_SIZE_PRIORITY` for the tables."""
    return _VEC_PRIORITY[vec] * 10 + _BLOCK_SIZE_PRIORITY[block_size]


def _build_registry() -> CandidateRegistry:
    reg = CandidateRegistry(
        _FAMILY, dim_vocabulary=NORM_DIM_VOCABULARY, require_build=True
    )
    cands = []
    for bs in _BLOCK_SIZES:
        for v in _VECS:
            prio = _candidate_priority(block_size=bs, vec=v)
            for kind in _KINDS:
                cands.append(
                    _make_candidate(kind=kind, block_size=bs, vec=v, priority=prio)
                )
            # Dynamic (AOT-generic) layernorm2d: the row width is a runtime
            # kernarg, so one binary admits any ``cols``; registered opt_in.
            # rmsnorm2d has no dynamic variant (RMSNorm2DSpec has no
            # ``dynamic`` field).
            cands.append(
                _make_candidate(
                    kind="layernorm", block_size=bs, vec=v, priority=prio, dynamic=True
                )
            )
    reg.extend(cands)
    return reg


NORM_REGISTRY = _build_registry()


def norm_candidates() -> Tuple[KernelCandidate, ...]:
    return NORM_REGISTRY.candidates()


def _kernel_id(req: NormRequest, candidate: KernelCandidate, spec) -> KernelId:
    request_hash = stable_json_hash(req.normalized(), n=16)
    spec_hash = stable_json_hash(asdict(spec), n=16)
    return KernelId(
        op="norm",
        family=_FAMILY,
        candidate=candidate.name,
        algorithm=candidate.algorithm,
        spec_id=candidate.spec_id,
        arch=req.arch,
        abi_version=candidate.abi_version,
        request_hash=request_hash,
        spec_hash=spec_hash,
    )


def registered_norm_combos(
    req: OperatorRequest,
) -> Tuple[Tuple[KernelCandidate, object], ...]:
    """Every registered norm candidate that can launch ``req``.

    Probes opt-in variants and expands each candidate's ``sweep_space``.
    Production :func:`dispatch_norm` is unchanged.
    """
    if _request_errors(req):
        return ()
    return NORM_REGISTRY.combos(req)


def norm_sweep_space(req: OperatorRequest) -> Sequence[object]:
    if _request_errors(req):
        return ()
    return NORM_REGISTRY.sweep_space(req)


def dispatch_norm_all(req: NormRequest) -> Tuple[DispatchResult, ...]:
    """Every eligible norm2d kernel for ``req``, including opt-in variants."""
    if _request_errors(req):
        return ()
    return NORM_REGISTRY.dispatch_all(req, kernel_id=_kernel_id)


# ===================================================================== #
# Dynamic (AOT-generic) candidates
# ===================================================================== #
#
# Same pattern as dispatch/families/batchnorm.py: layernorm2d's
# ``dynamic=True`` kernels (LayerNorm2DSpec.dynamic) make the row width a
# runtime kernarg, so one compiled binary admits any ``cols``. They are
# registered in NORM_REGISTRY itself, opt_in (see _build_registry): production
# ``auto`` dispatch never picks one, sweeps and explicit pins see them.


def dynamic_norm_candidates() -> Tuple[KernelCandidate, ...]:
    """Every registered dynamic (AOT-generic) layernorm2d candidate,
    unfiltered by any request."""
    return tuple(c for c in NORM_REGISTRY.candidates() if "_dyn_" in c.spec_id)


def dynamic_norm_candidates_for(req: NormRequest) -> Tuple[KernelCandidate, ...]:
    """Dynamic candidates admitting ``req``."""
    if _request_errors(req):
        return ()
    return tuple(c for c in dynamic_norm_candidates() if c.admits(req)[0])


def dispatch_norm(req: NormRequest, *, ranker: Ranker | None = None) -> DispatchResult:
    """Select a registered norm2d candidate for ``req``."""
    candidate = NORM_REGISTRY.select(req, ranker=ranker)
    spec = candidate.select_spec(req)
    kid = _kernel_id(req, candidate, spec)
    return DispatchResult(
        request=req,
        candidate=candidate,
        spec=spec,
        kernel_id=kid,
        grid=candidate.grid(spec, req),
        block=candidate.block(spec),
        signature=tuple(candidate.signature(spec)),
        explanation=(
            f"selected {candidate.name} for {req.kind} norm on {req.arch}",
            f"algorithm={candidate.algorithm}",
            f"spec_id={candidate.spec_id}",
            f"spec_hash={kid.spec_hash}",
            f"request_hash={kid.request_hash}",
        ),
    )
