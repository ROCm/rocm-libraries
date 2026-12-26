# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DSA top-k selection candidates: the request, the gates, and registration.

SCOPE -- what this dispatcher decides
-------------------------------------
Which top-k kernel serves a selection request. Top-k consumes the score matrix
the lightning indexer produced and emits the selected-index list the subset
attention gathers against.

Unlike the indexer, the dense-fallback boundary IS a gate here, and this is the
only layer that gates on it. The indexer scores every key regardless of how Sk
compares with k, so Sk is not part of its eligibility. Selecting the top k of k
or fewer candidates is the identity, which the kernel computes correctly but
which belongs on the dense path. That is a routing judgement, not a statement
about whether the kernel works, so it is declared here as a capability relation
rather than carried by the spec validator: a request can be filtered on it
without building a spec, and the refusal reads as a declared limit.

One candidate serves both gfx942 and gfx950. The body is arch-neutral: no matrix
cores, only the histogram, scan and atomic-add primitives both targets carry, so
there is nothing for a per-arch candidate to vary. That follows the same
explicit-arch-list pattern the multi-arch attention candidates use, rather than
registering two identical candidates under different names.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from kernels.common.dsa_topk import (
    int_field_errors,
    TOPK_SCORE_DTYPES,
    TopkSpec,
    TopkTileSpec,
    build_dsa_topk,
    dsa_topk_grid,
    dsa_topk_signature,
    is_valid_spec,
)
from rocke.core.arch import ArchTarget
from rocke.dispatch.core import (
    Capability,
    CandidateRegistry,
    DimRelation,
    KernelCandidate,
    OperatorRequest,
    ShapeRange,
    selector_matches,
)

FAMILY = "dsa_topk"
# EXPERIMENTAL, not a frozen serving contract. The selected-index layout is the
# interface the gather and IndexShare both consume, and neither exists yet, so
# the shape may still change before a stable "/v1" is declared; the suffix says
# so on the wire.
DSA_TOPK_ABI_VERSION = "rocke-dsa-topk/v1-experimental"

# Selection is over a score matrix, so the request geometry is the two score
# dimensions plus how many positions to keep. q_pos_base is a launch argument
# (the causal offset), not a selection dimension, so it is not carried here.
DSA_TOPK_DIM_VOCABULARY = ("seqlen_q", "seqlen_k", "k")

DSA_TOPK_FEATURES = frozenset()

_ARCHES = ("gfx942", "gfx950")

# Declared coverage a request can be filtered on without building a spec. The
# dense-fallback boundary rides here as a relation; the validator's
# spec-computed gates (block/wave cover, bin count against the scan width, the
# LDS budget) stay residual.
_TOPK_SHAPES = (
    ShapeRange("seqlen_q", min=1),
    ShapeRange("seqlen_k", min=2),
    ShapeRange("k", min=1),
)
_TOPK_RELATIONS = (DimRelation(lhs="seqlen_k", op=">", rhs="k"),)


@dataclass(frozen=True)
class TopkRequest(OperatorRequest):
    """Normalized DSA top-k selection request.

    ``seqlen_q`` is a run of consecutive query positions of a single sequence
    (one score matrix, one scalar ``q_pos_base`` with pos(q) = q_pos_base + q),
    not a batch axis, matching the indexer that produced the scores.
    ``seqlen_k`` is the key length Sk and ``k`` is the selection size.
    """

    seqlen_q: int
    seqlen_k: int
    k: int
    arch: str
    op: str = "dsa_topk"
    dtype: str = "f32"
    block_size: int = 256
    bits_per_pass: int = 8
    algorithm: str = "auto"
    spec_id: str = "auto"

    def normalized(self) -> dict:
        d = asdict(self)
        d["dtype"] = self.dtype.lower()
        return d

    def dims(self) -> dict[str, int]:
        return {
            "seqlen_q": int(self.seqlen_q),
            "seqlen_k": int(self.seqlen_k),
            "k": int(self.k),
        }

    def features(self) -> frozenset[str]:
        return frozenset()


def _request_errors(req: OperatorRequest) -> list[str]:
    if not isinstance(req, TopkRequest):
        return [f"expected TopkRequest, got {type(req).__name__}"]
    errors: list[str] = []
    if req.op != "dsa_topk":
        errors.append(f"unsupported op {req.op!r}")
    # Types first, and return on any, because every rule below compares these
    # fields and _spec copies them onto the spec. Reject, never coerce: the old
    # int() accepted bool, so bits_per_pass=True became 1 and selected a
    # 32-pass binary, and a float k was truncated instead of refused at the
    # dispatch trust boundary. Integral rather than int so a numpy integer,
    # which is a real integer, still passes. bool is an Integral subclass but a
    # flag, never a count or a dim. Matches dispatch/gdn/common.py.
    bad = int_field_errors(
        **{
            f: getattr(req, f)
            for f in ("seqlen_q", "seqlen_k", "k", "block_size", "bits_per_pass")
        }
    )
    if bad:
        errors.append(bad)
        return errors
    for field in ("seqlen_q", "seqlen_k", "k", "block_size", "bits_per_pass"):
        if int(getattr(req, field)) <= 0:
            errors.append(f"{field} must be positive")
    try:
        ArchTarget.from_gfx(req.arch)
    except KeyError as e:
        errors.append(str(e))
    return errors


_selector_matches = selector_matches


def _spec(req: OperatorRequest) -> TopkSpec:
    # Defensive, and no test fails without it: every caller reaches _spec
    # behind _request_errors, which refuses a non-TopkRequest by type. It is
    # kept so a future caller that skips that check fails here rather than on
    # a missing attribute.
    assert isinstance(req, TopkRequest)
    # No int() coercion: _request_errors runs first and refuses anything that
    # is not an Integral, so a cast here could only hide a malformed request
    # (True -> 1, 2.5 -> 2) that the trust boundary already rejected. int() is
    # still applied to numpy integers, which are Integral and must narrow to a
    # plain int for the spec to serialize.
    return TopkSpec(
        seqlen_q=int(req.seqlen_q),
        seqlen_k=int(req.seqlen_k),
        k=int(req.k),
        dtype=req.dtype.lower(),
        tile=TopkTileSpec(
            block_size=int(req.block_size),
            bits_per_pass=int(req.bits_per_pass),
        ),
    )


def _grid(spec: TopkSpec, req: OperatorRequest):
    # The grid is fully determined by the spec; the request is accepted for
    # signature parity with the family's grid callback.
    return dsa_topk_grid(spec)


def make_topk_candidate() -> KernelCandidate:
    """Build the DSA top-k candidate (radix select, gfx942 and gfx950)."""

    def support(req: OperatorRequest):
        errors = _request_errors(req)
        if errors:
            return False, "; ".join(errors)
        assert isinstance(req, TopkRequest)
        ok, why = _selector_matches(req, candidate)
        if not ok:
            # Reached by a request naming another algorithm or spec_id, which
            # is how a sweep asks for one candidate out of a family.
            return False, why
        return is_valid_spec(_spec(req), arch=req.arch)

    def select(req: OperatorRequest):
        # Defensive, and no test fails without it: every caller reaches select
        # through admits, so this re-asks a question already answered. It is
        # kept because select is public and a direct caller would otherwise
        # build a spec for a request the candidate refuses.
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"dsa_topk_radix does not support request: {why}")
        return _spec(req)

    candidate = KernelCandidate(
        name="dsa_topk_radix",
        family=FAMILY,
        algorithm="radix_select_v1",
        spec_id="radix_select_v1",
        abi_version=DSA_TOPK_ABI_VERSION,
        priority=10,
        capability=Capability(
            arches=_ARCHES,
            dtypes=TOPK_SCORE_DTYPES,
            shapes=_TOPK_SHAPES,
            relations=_TOPK_RELATIONS,
            supports_features=frozenset(),
        ),
        _supports=support,
        select_spec=select,
        build=build_dsa_topk,
        grid=_grid,
        block=lambda spec: (spec.tile.block_size, 1, 1),
        signature=dsa_topk_signature,
        sweep_space=lambda req: (select(req),) if candidate.admits(req)[0] else (),
    )
    return candidate


def register(registry: CandidateRegistry) -> None:
    registry.register(make_topk_candidate())


__all__ = [
    "DSA_TOPK_ABI_VERSION",
    "DSA_TOPK_DIM_VOCABULARY",
    "DSA_TOPK_FEATURES",
    "FAMILY",
    "TopkRequest",
    "_request_errors",
    "_selector_matches",
    "make_topk_candidate",
    "register",
]
