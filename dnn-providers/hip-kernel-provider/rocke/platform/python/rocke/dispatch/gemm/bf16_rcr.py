# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""BF16 RCR UniversalGemm dispatcher case (one :class:`RcrGemmFamily`).

The second GEMM-family case. It shares every candidate with :mod:`fp16_rcr`
through :class:`~.rcr_family.RcrGemmFamily`; what differs is passed in:

* the CDNA cshuffle candidate's MMA atom geometry: a 16x16 warp tile with a
  4x4 warp grid rather than fp16's 32x32 / 2x2. (This is a historical choice,
  not an atom gap: the arch catalog has bf16 32x32x8 on gfx90a/gfx942 and
  32x32x8 / 32x32x16 on gfx950. The DTL ping-pong candidate shares fp16's
  16x16 geometry.)
* the arch lists (below) and the decode candidate's row guard and layouts.
"""

from __future__ import annotations

from collections.abc import Sequence

from ...instances.common.gemm_mn_operand import GEMM_LAYOUTS
from ...instances.common.gemm_universal import TileSpec, TraitSpec, UniversalGemmSpec
from ..core import (
    DispatchResult,
    KernelCandidate,
    OperatorRequest,
    Ranker,
    selector_matches,  # noqa: F401 - the candidates bind the core helper
)
from .common import GemmRequest
from .rcr_family import UNIVERSAL_GEMM_ALGORITHM, RcrGemmFamily
from .rcr_family import grid as _grid  # noqa: F401 - imported by tests

# Explicit gfx targets rather than a cdna/rdna family label; see fp16_rcr for
# why family is the wrong gate. As there, a candidate admits a target when its
# list names the target or its generic (the row arch_specs.json points the
# target at). bf16's CDNA lists differ from fp16's: gfx90a has the 16x16x16 bf16
# atom the cshuffle candidate needs, and the decode candidate's deep-K 16x16x32
# bf16 atom exists only on gfx950.
_CDNA_MFMA_BF16 = ("gfx90a", "gfx942", "gfx950")
_CDNA_MEM_BF16 = ("gfx942", "gfx950")
_CDNA_DECODE_BF16 = ("gfx950",)  # (gfx942: the padded fallback's 16-row tile)


def _cshuffle_tile_trait(arch: str) -> tuple[TileSpec, TraitSpec]:
    # The 128x128 cshuffle tile is built from a 16x16 atom with a 4x4 warp
    # grid (block_size = 4*4*64 = 1024); a historical choice -- bf16 32x32 atoms
    # do exist on CDNA (see the module docstring). tile_k widens to the largest
    # atom K available on the arch (32 on gfx950).
    tk = 32 if arch == "gfx950" else 16
    tile = TileSpec(
        tile_m=128,
        tile_n=128,
        tile_k=tk,
        warp_m=4,
        warp_n=4,
        warp_k=1,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=tk,
    )
    return tile, TraitSpec(
        pipeline="compv4", scheduler="intrawave", epilogue="cshuffle"
    )


_RCR = RcrGemmFamily(
    dtype="bf16",
    cshuffle_tile_trait=_cshuffle_tile_trait,
    cdna_arches=_CDNA_MFMA_BF16,
    mem_arches=_CDNA_MEM_BF16,
    decode=True,
    decode_arches=_CDNA_DECODE_BF16,
    decode_layouts=GEMM_LAYOUTS,
    decode_row_guard=True,
)

_FAMILY = _RCR.family
_ALGORITHM = UNIVERSAL_GEMM_ALGORITHM
GEMM_BF16_RCR_ABI_VERSION = _RCR.abi_version
GEMM_BF16_REGISTRY = _RCR.registry
_SELECTED_NAME = _RCR.selected_name
_SELECTED_SKINNY_NAME = _RCR.selected_skinny_name
_request_errors = _RCR.request_errors
_make_spec = _RCR.make_spec
_make_candidate = _RCR.make_candidate
_kernel_id = _RCR.kernel_id
_spec_cdna_dtl_pingpong = _RCR.spec_cdna_dtl_pingpong
_spec_cdna_dtl_ring_small = _RCR.spec_cdna_dtl_ring_small


def gemm_bf16_candidates() -> tuple[KernelCandidate, ...]:
    return GEMM_BF16_REGISTRY.candidates()


def build_kernel(result: DispatchResult):
    """Deprecated in favour of ``result.build()``.

    Kept because benchmark harnesses and examples import it by name; it now
    delegates so there is one definition of how a selection becomes IR.
    """
    return result.build()


def registered_gemm_bf16_combos(
    req: OperatorRequest,
) -> tuple[tuple[KernelCandidate, UniversalGemmSpec], ...]:
    """Every registered BF16 RCR candidate that can launch ``req``.

    Probes opt-in variants and expands each candidate's ``sweep_space``.
    Production :func:`dispatch_gemm_bf16` is unchanged.
    """
    return _RCR.combos(req)


def gemm_bf16_sweep_space(req: OperatorRequest) -> Sequence[UniversalGemmSpec]:
    """Bounded sweep space from all registered BF16 RCR candidates."""
    return _RCR.sweep_space(req)


def dispatch_gemm_bf16_all(req: GemmRequest) -> tuple[DispatchResult, ...]:
    """Every eligible BF16 RCR kernel for ``req``, including opt-in variants."""
    return _RCR.dispatch_all(req)


def dispatch_gemm_bf16(
    req: GemmRequest, *, ranker: Ranker | None = None
) -> DispatchResult:
    """Select a registered BF16 RCR UniversalGemm candidate for ``req``."""
    return _RCR.dispatch(req, ranker=ranker)
