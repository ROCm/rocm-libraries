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
from kernels.common.attention_unified import (
    supports_native_unified_attention_coverage,
    unified_lse_path_gate,
)
from rocke.dispatch.core import Capability, KernelCandidate, ShapeRange
from rocke.dispatch.tuning import make_tuned_candidate

from .common import (
    ATTENTION_ABI_VERSION,
    ATTENTION_FEATURES,
    DROPOUT_FEATURES,
    FAMILY,
    UNIFIED_BLOCK_SIZES,
    UNIFIED_DTYPES,
    UNIFIED_HEAD_SIZES,
    AttentionRequest,
    _dense_kernel_module,
    _request_errors,
    _tuning_problem,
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
    """Coverage for one geometry variant. The scalar coverage check refuses LSE
    and dropout (the scalar kernel has neither), so it is asked about the problem
    with both off, and an LSE or dropout request must also pass the gate of the
    variant's own path: the split-KV or tiled 2D gate owns which arches and
    features can write LSE or take dropout."""
    path_gate = unified_lse_path_gate(variant.path)

    def precheck(req):
        problem = _tuning_problem(req)
        ok, why = supports_native_unified_attention_coverage(problem, arch=variant.arch)
        if ok and (problem.emit_lse or problem.dropout or problem.dropout_mask):
            return path_gate(problem, arch=variant.arch)
        return ok, why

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


def make_tuning_candidate(variant: AttentionGeometryVariant) -> KernelCandidate:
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

        if spec.path == "3d":
            segment, _ = tiled_3d_signatures(
                spec.arch,
                spec.kernel_spec.dtype,
                kv_dtype=spec.kernel_spec.kv_storage_dtype,
            )
            return segment
        return tiled_2d_signature(
            spec.arch,
            spec.kernel_spec.dtype,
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
            supports_features=_tuning_features(variant),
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
) -> KernelCandidate:
    """One dense candidate. ``base_spec(req)`` is its default kernel spec (raise
    ``ValueError`` when the request cannot have one); ``supports`` is the
    kernel's own validator; ``features`` is the capability's feature set
    (``layout_dense`` is added: every dense kernel reads contiguous tensors);
    ``algorithm`` the selector a pin names it by; ``recorded`` names the
    fields ``base_spec`` resolves per problem (see
    :meth:`rocke.dispatch.tuning.KnobSpace.recorded`); ``derived`` recomputes
    problem fields that depend on the knobs (see :class:`.DenseSpace`);
    ``axis_names`` limits the knobs the candidate takes (``None``: every
    declared dense axis; empty: its default spec only)."""

    def bind_torch(request, spec, tensors, **kwargs):
        from .bindings import bind_dense_attention_torch

        return bind_dense_attention_torch(request, spec, tensors, **kwargs)

    return make_tuned_candidate(
        name=name,
        family=FAMILY,
        algorithm=algorithm,
        spec_id=spec_id,
        abi_version=ATTENTION_ABI_VERSION,
        priority=3,
        capability=Capability(
            arches=(arch,),
            dtypes=("bf16", "fp16"),
            supports_features=frozenset(features) | {"layout_dense"},
        ),
        space=DenseSpace(
            abi=ATTENTION_ABI_VERSION,
            arch=arch,
            path="dense",
            variant_id=variant_id,
            candidate_name=name,
            supports=supports,
            recorded_fields=frozenset(recorded),
            derived=derived,
            axis_names=axis_names,
        ),
        base=base_spec,
        request_errors=_request_errors,
        signature=lambda spec: _dense_kernel_module(arch).attention_dense_signature(
            spec.kernel_spec
        ),
        build=lambda spec, arch_: spec.build(arch_),
        bind_torch=bind_torch,
        grid=lambda spec, req: spec.launch_grid(),
    )
