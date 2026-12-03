# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""FP16 RCR UniversalGemm dispatcher case (one :class:`RcrGemmFamily`)."""

from __future__ import annotations

from collections.abc import Sequence

from ...instances.common.gemm_universal import TileSpec, TraitSpec, UniversalGemmSpec
from ..core import (
    DispatchResult,
    KernelCandidate,
    OperatorRequest,
    Ranker,
    selector_matches,  # noqa: F401 - the candidates bind the core helper
)
from .common import G1_F16_DECODE, GemmRequest
from .rcr_family import UNIVERSAL_GEMM_ALGORITHM, RcrGemmFamily
from .rcr_family import grid as _grid  # noqa: F401 - imported by tests

# Explicit gfx targets rather than a cdna/rdna family label. Family does not
# imply wave size -- gfx1250 is cdna at wave32 -- so a family gate would admit a
# wave32 target into these wave64 MFMA candidates. A candidate admits a target
# when its list names the target or its generic (the row arch_specs.json points
# the target at); any other target is one the candidate was never built or run
# against.
_CDNA_MFMA_FP16 = ("gfx942", "gfx950")


def _cshuffle_tile_trait(arch: str) -> tuple[TileSpec, TraitSpec]:
    # 32x32 atoms on a 2x2 warp grid; tile_k 16 (32x32x8 atoms) on gfx942
    deep = arch != "gfx942"
    tile = TileSpec(
        tile_m=128,
        tile_n=128,
        tile_k=32 if deep else 16,
        warp_m=2,
        warp_n=2,
        warp_k=1,
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=16 if deep else 8,
    )
    return tile, TraitSpec(
        pipeline="compv4", scheduler="intrawave", epilogue="cshuffle"
    )


_RCR = RcrGemmFamily(
    dtype="fp16",
    cshuffle_tile_trait=_cshuffle_tile_trait,
    cdna_arches=_CDNA_MFMA_FP16,
    mem_arches=_CDNA_MFMA_FP16,
    # the bf16 decode body for f16 (``common.G1_F16_DECODE``)
    decode=G1_F16_DECODE,
    decode_arches=_CDNA_MFMA_FP16,
    decode_layouts=("RCR",),
    decode_row_guard=False,
)

_FAMILY = _RCR.family
_ALGORITHM = UNIVERSAL_GEMM_ALGORITHM
GEMM_FP16_RCR_ABI_VERSION = _RCR.abi_version
GEMM_FP16_REGISTRY = _RCR.registry
_SELECTED_NAME = _RCR.selected_name
_SELECTED_SKINNY_NAME = _RCR.selected_skinny_name
_request_errors = _RCR.request_errors
_make_spec = _RCR.make_spec
_make_candidate = _RCR.make_candidate
_kernel_id = _RCR.kernel_id
_spec_cdna_dtl_pingpong = _RCR.spec_cdna_dtl_pingpong
_spec_cdna_dtl_ring_small = _RCR.spec_cdna_dtl_ring_small


def gemm_fp16_candidates() -> tuple[KernelCandidate, ...]:
    return GEMM_FP16_REGISTRY.candidates()


def build_kernel(result: DispatchResult):
    """Deprecated in favour of ``result.build()``.

    Kept because benchmark harnesses and examples import it by name; it now
    delegates so there is one definition of how a selection becomes IR.
    """
    return result.build()


def registered_gemm_fp16_combos(
    req: OperatorRequest,
) -> tuple[tuple[KernelCandidate, UniversalGemmSpec], ...]:
    """Every registered FP16 RCR candidate that can launch ``req``.

    Probes opt-in variants and expands each candidate's ``sweep_space``.
    Production :func:`dispatch_gemm_fp16` is unchanged.
    """
    return _RCR.combos(req)


def gemm_fp16_sweep_space(req: OperatorRequest) -> Sequence[UniversalGemmSpec]:
    """Bounded sweep space from all registered FP16 RCR candidates."""
    return _RCR.sweep_space(req)


def dispatch_gemm_fp16_all(req: GemmRequest) -> tuple[DispatchResult, ...]:
    """Every eligible FP16 RCR kernel for ``req``, including opt-in variants."""
    return _RCR.dispatch_all(req)


def dispatch_gemm_fp16(
    req: GemmRequest, *, ranker: Ranker | None = None
) -> DispatchResult:
    """Select a registered FP16 RCR UniversalGemm candidate for ``req``."""
    return _RCR.dispatch(req, ranker=ranker)
