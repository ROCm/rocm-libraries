# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DSA lightning-indexer dispatcher family (path-level selection).

Backed by the gfx942 lightning-indexer kernel. This module owns only the
assembly -- the registry, the entry point, and the re-exports that make
``dispatch.dsa`` one import for callers. What the candidate is lives in the arch
module that owns it; see :mod:`.common` for the scope of the dispatch decision.

Its own registry, not the unified attention registry: a DSA geometry must not
become selectable for a standard attention request as a side effect, exactly as
MLA takes its own registry.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Sequence, Tuple

from rocke.dispatch.core import (
    CandidateRegistry,
    DispatchResult,
    KernelCandidate,
    KernelId,
    OperatorRequest,
    Ranker,
    make_kernel_id,
    stable_json_hash,
)

from . import gfx942, gfx950
from . import topk as _topk
from .common import (
    FAMILY,
    DSA_INDEXER_ABI_VERSION,
    DSA_INDEXER_DIM_VOCABULARY,
    DSA_INDEXER_FEATURES,
    IndexerRequest,
    _request_errors,
)
from .topk import (
    DSA_TOPK_ABI_VERSION,
    DSA_TOPK_DIM_VOCABULARY,
    DSA_TOPK_FEATURES,
    TopkRequest,
)
from .topk import FAMILY as TOPK_FAMILY
from .topk import _request_errors as _topk_request_errors

# ``require_build=True``: the candidate maps 1:1 to an emitted kernel with a real
# builder, so a candidate that cannot compile has no reason to be selectable.
DSA_INDEXER_REGISTRY = CandidateRegistry(
    FAMILY, dim_vocabulary=DSA_INDEXER_DIM_VOCABULARY, require_build=True
)
for _module in (gfx942, gfx950):
    _module.register(DSA_INDEXER_REGISTRY)

# Top-k takes its own registry rather than joining the indexer's: they are two
# operators with different requests and different eligibility (the indexer
# scores whatever Sk it is given, top-k refuses Sk <= k), so sharing a registry
# would let a selection request be answered by a scoring candidate.
DSA_TOPK_REGISTRY = CandidateRegistry(
    TOPK_FAMILY, dim_vocabulary=DSA_TOPK_DIM_VOCABULARY, require_build=True
)
_topk.register(DSA_TOPK_REGISTRY)


def indexer_candidates() -> Tuple[KernelCandidate, ...]:
    return DSA_INDEXER_REGISTRY.candidates()


def _kernel_id(req: IndexerRequest, candidate: KernelCandidate, spec: Any) -> KernelId:
    return make_kernel_id(req, candidate, spec, op="lightning_indexer")


def indexer_sweep_space(req: OperatorRequest) -> Sequence[Any]:
    if _request_errors(req):
        return ()
    specs = []
    seen = set()
    for candidate in DSA_INDEXER_REGISTRY.supported(req):
        spec = candidate.select_spec(req)
        h = stable_json_hash(asdict(spec), n=16)
        if h not in seen:
            seen.add(h)
            specs.append(spec)
    return tuple(specs)


def priority_ranker(
    request: OperatorRequest, candidates: Sequence[KernelCandidate]
) -> Sequence[KernelCandidate]:
    """Default engine-level ranker: honor registered ``(priority, name)`` order.

    ``CandidateRegistry.supported`` already returns candidates sorted ascending
    by ``(priority, name)``, so this is an identity pass. It exists as a named
    seam for the MFMA/fp8 candidates that will join the family later.
    """
    return candidates


def dispatch_lightning_indexer(
    req: IndexerRequest, *, ranker: Ranker | None = None
) -> DispatchResult:
    """Select the lightning-indexer kernel for ``req``."""
    candidate = DSA_INDEXER_REGISTRY.select(req, ranker=ranker or priority_ranker)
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
            f"selected {candidate.name} ({candidate.algorithm}) on {req.arch}",
            f"algorithm={candidate.algorithm}",
            f"spec_id={candidate.spec_id}",
            f"seqlen_q={req.seqlen_q} seqlen_k={req.seqlen_k}",
            f"n_index_heads={req.n_index_heads} index_head_dim={req.index_head_dim}",
            f"spec_hash={kid.spec_hash}",
            f"request_hash={kid.request_hash}",
        ),
    )


def topk_candidates() -> Tuple[KernelCandidate, ...]:
    return DSA_TOPK_REGISTRY.candidates()


def _topk_kernel_id(
    req: TopkRequest, candidate: KernelCandidate, spec: Any
) -> KernelId:
    return make_kernel_id(req, candidate, spec, op="dsa_topk")


# The three family sweep entry points, over the top-k registry. They delegate to
# the generic registry rather than hand-rolling the walk, following the
# families/norm.py template, and each short-circuits on request errors so a
# malformed request yields nothing instead of raising mid-walk.


def registered_topk_combos(
    req: OperatorRequest,
) -> Tuple[Tuple[KernelCandidate, Any], ...]:
    """Every registered top-k candidate that can launch ``req``.

    Probes opt-in variants and expands each candidate's ``sweep_space``.
    Production :func:`dispatch_dsa_topk` is unchanged.
    """
    if _topk_request_errors(req):
        return ()
    return DSA_TOPK_REGISTRY.combos(req)


def topk_sweep_space(req: OperatorRequest) -> Sequence[Any]:
    if _topk_request_errors(req):
        return ()
    return DSA_TOPK_REGISTRY.sweep_space(req)


def dispatch_dsa_topk_all(req: TopkRequest) -> Tuple[DispatchResult, ...]:
    """Every eligible top-k kernel for ``req``, including opt-in variants."""
    if _topk_request_errors(req):
        return ()
    return DSA_TOPK_REGISTRY.dispatch_all(req, kernel_id=_topk_kernel_id)


def dispatch_dsa_topk(
    req: TopkRequest, *, ranker: Ranker | None = None
) -> DispatchResult:
    """Select the top-k selection kernel for ``req``."""
    candidate = DSA_TOPK_REGISTRY.select(req, ranker=ranker or priority_ranker)
    spec = candidate.select_spec(req)
    kid = _topk_kernel_id(req, candidate, spec)
    return DispatchResult(
        request=req,
        candidate=candidate,
        spec=spec,
        kernel_id=kid,
        grid=candidate.grid(spec, req),
        block=candidate.block(spec),
        signature=tuple(candidate.signature(spec)),
        explanation=(
            f"selected {candidate.name} ({candidate.algorithm}) on {req.arch}",
            f"algorithm={candidate.algorithm}",
            f"spec_id={candidate.spec_id}",
            f"seqlen_q={req.seqlen_q} seqlen_k={req.seqlen_k} k={req.k}",
            f"spec_hash={kid.spec_hash}",
            f"request_hash={kid.request_hash}",
        ),
    )


__all__ = [
    "DSA_INDEXER_ABI_VERSION",
    "DSA_INDEXER_DIM_VOCABULARY",
    "DSA_INDEXER_FEATURES",
    "DSA_INDEXER_REGISTRY",
    "DSA_TOPK_ABI_VERSION",
    "DSA_TOPK_DIM_VOCABULARY",
    "DSA_TOPK_FEATURES",
    "DSA_TOPK_REGISTRY",
    "IndexerRequest",
    "TopkRequest",
    "dispatch_dsa_topk",
    "dispatch_dsa_topk_all",
    "dispatch_lightning_indexer",
    "indexer_candidates",
    "indexer_sweep_space",
    "priority_ranker",
    "registered_topk_combos",
    "topk_candidates",
    "topk_sweep_space",
]
