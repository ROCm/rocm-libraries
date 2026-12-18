# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Attention's tuned candidates, built on :func:`rocke.dispatch.tuning.make_tuned_candidate`.

:func:`make_tuning_candidate` builds one per unified geometry variant and
:func:`make_dense_candidate` one per dense candidate. Each supplies its space,
the per-request base the space builds from, and attention's signature, grid,
and Torch binding; admission, pin resolution and sweeping are shared.
"""

from __future__ import annotations

from typing import Callable, Mapping, Optional

from kernels.common._attention_dropout import DROPOUT_ROUND_FORMS
from rocke.dispatch.core import Capability, KernelCandidate, ShapeRange
from rocke.dispatch.tuning import make_tuned_candidate

from .common import (
    ATTENTION_ABI_VERSION,
    ATTENTION_FEATURES,
    DENSE_ATTENTION_ABI_VERSION,
    DROPOUT_FEATURES,
    FAMILY,
    UNIFIED_BLOCK_SIZES,
    UNIFIED_DTYPES,
    UNIFIED_HEAD_SIZES,
    AttentionRequest,
    _dense_kernel_module,
    _request_errors,
    _tuning_problem,
    _unified_path_coverage,
)
from .dense_rules import DenseSpace, DenseSupports
from .unified_rules import TUNING_ALGORITHM, AttentionGeometryVariant, unified_space

# The dense selectors. gfx942's tuned candidate has a space covering both bodies
# (its qbminor candidate fixes the grid one); on gfx950 the grid and persistent
# bodies serve different features, so each is its own algorithm (wide DMA is a
# second candidate of the persistent one, qbminor a second of the grid one).
DENSE_ALGORITHM = "attention_dense"
DENSE_GRID_ALGORITHM = "attention_dense_grid"
DENSE_PERSIST_ALGORITHM = "attention_dense_persist"
# Every algorithm that routes through the dense launch path (SDPA's dense
# gate, ``dispatch.sdpa.bind_dense``, builds its own "which algorithms do I
# serve" set from this one; so does the attention route-coverage test), so a
# new dense candidate cannot go unnoticed by only adding a literal nobody
# re-checks.
DENSE_ALGORITHMS = frozenset(
    {DENSE_ALGORITHM, DENSE_GRID_ALGORITHM, DENSE_PERSIST_ALGORITHM}
)


def _tuning_precheck(variant: AttentionGeometryVariant):
    """Coverage for one geometry variant, judged by ``_unified_path_coverage``
    on the variant's own path: the scalar check with the tiled-only features
    (additive bias, LSE, dropout) stripped, then that path's gate for those
    features."""

    def precheck(req):
        problem = _tuning_problem(req)
        return _unified_path_coverage(req, problem, variant.path, variant.arch)

    return precheck


# Codepaths whose spec refuses dropout: the non-transposed 32x32 bodies hold P
# in a layout the mask does not follow.
_NO_DROPOUT_CODEPATHS = frozenset({("gfx950", "wide32"), ("gfx942", "wide32x8")})


def _tuning_features(variant: AttentionGeometryVariant) -> frozenset:
    """The features one unified geometry serves; the gfx942 4-warp GQA builder
    refuses LSE and dropout (see _GFX942_4WARP_LSE_REFUSAL)."""
    if variant.builder_kind == "gfx942_4warp_gqa":
        return ATTENTION_FEATURES
    features = ATTENTION_FEATURES | {"lse"}
    if (
        variant.path == "2d"
        and variant.arch in DROPOUT_ROUND_FORMS
        and (variant.arch, variant.codepath) not in _NO_DROPOUT_CODEPATHS
    ):
        features |= DROPOUT_FEATURES
    return features


def make_tuning_candidate(
    variant: AttentionGeometryVariant, extra_features: frozenset = frozenset()
) -> KernelCandidate:
    """One unified tuning candidate. ``extra_features`` are request features the
    arch module declares for this variant's geometry on top of the common ones
    (e.g. ``attn_bias``)."""

    def build(spec, arch):
        from .tuning_specs import validate_explicit_fp8_encoding

        validate_explicit_fp8_encoding(
            arch=arch,
            use_fp8=spec.kernel_spec.kv_storage_dtype == "fp8e4m3",
            fp8_fnuz=spec.fp8_fnuz,
        )
        return spec.build(arch)

    def signature(spec):
        from kernels.common.attention_unified import (
            tiled_2d_signature,
            tiled_3d_signatures,
        )

        # Only the gfx950 specs declare the field.
        bias = bool(getattr(spec.kernel_spec, "use_additive_bias", False))
        if spec.path == "3d":
            segment, _ = tiled_3d_signatures(
                spec.arch,
                spec.kernel_spec.dtype,
                kv_dtype=spec.kernel_spec.kv_storage_dtype,
                include_additive_bias=bias,
            )
            return segment
        return tiled_2d_signature(
            spec.arch,
            spec.kernel_spec.dtype,
            include_additive_bias=bias,
            kv_dtype=spec.kernel_spec.kv_storage_dtype,
            emit_lse=bool(getattr(spec.kernel_spec, "emit_lse", False)),
            dropout=bool(getattr(spec.kernel_spec, "dropout", False)),
            dropout_mask=bool(getattr(spec.kernel_spec, "dropout_mask", False)),
        )

    def bind_torch(request, spec, tensors, **kwargs):
        from .bindings import bind_tuning_attention_torch

        payload = dict(tensors)
        if "problem" not in payload:
            payload["problem"] = _tuning_problem(request)
        return bind_tuning_attention_torch(request, spec, payload, **kwargs)

    return make_tuned_candidate(
        name=variant.candidate_name,
        family=FAMILY,
        algorithm=TUNING_ALGORITHM,
        spec_id=variant.spec_id,
        abi_version=ATTENTION_ABI_VERSION,
        priority=30,
        capability=Capability(
            arches=(variant.arch,),
            dtypes=UNIFIED_DTYPES,
            shapes=(
                ShapeRange("hdim_q", allowed=UNIFIED_HEAD_SIZES),
                ShapeRange("kv_block_size", allowed=UNIFIED_BLOCK_SIZES),
            ),
            supports_features=_tuning_features(variant) | frozenset(extra_features),
        ),
        space=unified_space(variant),
        base=_tuning_problem,
        request_errors=_request_errors,
        precheck=_tuning_precheck(variant),
        signature=signature,
        build=build,
        bind_torch=bind_torch,
        grid=lambda spec, req: spec.launch_grid(_tuning_problem(req)),
    )


def _dense_packed_precheck(req: AttentionRequest) -> tuple[bool, str]:
    """A ``layout='ragged'`` request is a dense kernel's only as one packed
    sequence: the binding views the packed ``[S, H, D]`` tensors as the one
    ``[1, S, H, D]`` row. Everything else is refused as ``NOT_YET_IMPLEMENTED``:
    these are gaps in this binding's wiring, not kernel limits. gfx950's dense
    kernel has a contiguous varlen body (packed rows through ``cu_seqlens``, and
    a packed LSE layout) and gfx942's refuses varlen as not yet supported, but
    the request wires neither; fp8 K/V and a bias would view like the other
    operands but have no packed form here. One query row is the same kind of
    gap: the strided decode kernel reads K/V as a strided view, and the packed
    ``[Sk, Hkv, D]`` viewed as ``[1, Sk, Hkv, D]`` is such a view, but the
    binding does not route a packed row to it."""
    layout = req.layout.strip().lower() if isinstance(req.layout, str) else ""
    if layout != "ragged":
        return True, "ok"
    if int(req.seqlen_q) <= 1:
        return False, (
            "NOT_YET_IMPLEMENTED: layout='ragged' with one query row has no "
            "packed dense route; the packed K/V row view is not wired to the "
            "strided decode kernel"
        )
    if int(req.batch) != 1:
        return False, (
            "NOT_YET_IMPLEMENTED: layout='ragged' is served on a dense kernel as "
            f"one packed sequence (batch=1), not batch={int(req.batch)}; "
            "multi-sequence varlen is not wired from the request"
        )
    for stated, what in (
        (req.emit_lse, "an LSE output"),
        (req.use_attn_bias, "an additive bias"),
        (req.use_fp8, "fp8 K/V"),
    ):
        if stated:
            return False, (
                f"NOT_YET_IMPLEMENTED: the packed dense binding has no form for {what}"
            )
    return True, "ok"


def make_dense_candidate(
    *,
    arch: str,
    name: str,
    spec_id: str,
    variant_id: str,
    base_spec: Callable[[AttentionRequest], object],
    supports: DenseSupports,
    features: frozenset,
    algorithm: str = DENSE_ALGORITHM,
    recorded: frozenset = frozenset(),
    derived: Optional[
        Callable[[object, Mapping[str, object]], Mapping[str, object]]
    ] = None,
    axis_names: Optional[frozenset] = None,
    pinned_axes: frozenset = frozenset(),
) -> KernelCandidate:
    """One dense candidate. ``base_spec(req)`` is its default kernel spec (raise
    ``ValueError`` when the request cannot have one); ``supports`` is the
    kernel's own validator; ``features`` is the capability's feature set
    (``layout_dense`` is added: every dense kernel reads ``[B, S, H, D]`` tensors;
    so is ``layout_ragged``, for one packed sequence viewed as one such row: see
    :func:`_dense_packed_precheck`); ``algorithm`` the selector a pin names it
    by; ``recorded`` names the
    fields ``base_spec`` resolves per problem (see
    :meth:`rocke.dispatch.tuning.KnobSpace.recorded`); ``derived`` recomputes
    problem fields that depend on the knobs (see :class:`.DenseSpace`);
    ``axis_names`` limits the knobs the candidate takes (``None``: every
    declared dense axis; empty: its default spec only); ``pinned_axes`` names the
    axes its grid fixes for every problem (see :class:`.DenseSpace`)."""

    def bind_torch(request, spec, tensors, **kwargs):
        from .bindings import bind_dense_attention_torch

        return bind_dense_attention_torch(request, spec, tensors, **kwargs)

    return make_tuned_candidate(
        name=name,
        family=FAMILY,
        algorithm=algorithm,
        spec_id=spec_id,
        abi_version=DENSE_ATTENTION_ABI_VERSION,
        priority=3,
        capability=Capability(
            arches=(arch,),
            dtypes=("bf16", "fp16"),
            supports_features=frozenset(features) | {"layout_dense", "layout_ragged"},
        ),
        space=DenseSpace(
            abi=DENSE_ATTENTION_ABI_VERSION,
            arch=arch,
            path="dense",
            variant_id=variant_id,
            candidate_name=name,
            supports=supports,
            recorded_fields=frozenset(recorded),
            derived=derived,
            axis_names=axis_names,
            pinned_axes=frozenset(pinned_axes),
        ),
        base=base_spec,
        request_errors=_request_errors,
        precheck=_dense_packed_precheck,
        signature=lambda spec: _dense_kernel_module(arch).attention_dense_signature(
            spec.kernel_spec
        ),
        build=lambda spec, arch_: spec.build(arch_),
        bind_torch=bind_torch,
        grid=lambda spec, req: spec.launch_grid(),
    )
