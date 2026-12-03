# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dtype-generic RCR UniversalGemm dispatcher family.

:mod:`fp16_rcr` and :mod:`bf16_rcr` are one :class:`RcrGemmFamily` each. A
family registers the same candidates for every dtype; what differs per dtype
is passed in:

* the CDNA cshuffle default's tile (``cshuffle_tile_trait``): fp16 uses 32x32
  atoms on a 2x2 warp grid, bf16 16x16 atoms on 4x4 (a historical choice, not
  an atom gap);
* the arch lists of the cshuffle, memory-bound and decode candidates;
* whether the decode candidate is registered, its layouts, and whether its
  padded rows load zeros when ``common.G1_ADAPT`` is off (``decode_row_guard``).

It reuses the GEMM-family machinery of :mod:`common`: the dtype-/layout-generic
request validation (:func:`rcr_request_errors`), a declared :class:`Capability`
per candidate, whose explicit ``arches`` list keeps RDNA/WMMA candidates off
CDNA arches and CDNA candidates off RDNA ones, and the generic config predicate
plus the builder's validity gate (:func:`universal_spec_supported`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, replace

from ...core.arch import ArchTarget
from ...helpers.spec import ceil_div_grid
from ...instances.common.gemm_mn_operand import GEMM_LAYOUTS
from ...instances.common.gemm_universal import (
    DataSpec,
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    build_universal_gemm,
    check_launch_shape,
    launch_shape_error,
)
from ..core import (
    CandidateRegistry,
    Capability,
    DispatchResult,
    KernelCandidate,
    KernelId,
    OperatorRequest,
    Ranker,
    ShapeRange,
    normalize_selector,
    selector_matches,
    stable_json_hash,
)
from . import common as _gc
from . import selector as _selector
from .binding import gemm_rcr_binding
from .common import (
    DTL_PINGPONG_ARCHES,
    DTL_RING_PAD_ARCHES,
    DTL_RING_SMALL_ARCHES,
    G1_PAD_FALLBACK_ARCHES,
    G5_VGPR_ARCHES,
    G5_VGPR_PRIORITY,
    GEMM_DIM_VOCABULARY,
    R3_KPROXY_ARCHES,
    R3_KPROXY_LAYOUTS,
    RDNA_WMMA_GEMM_ARCHES,
    UNIVERSAL_FALLBACK,
    UNIVERSAL_FALLBACK_ARCHES,
    GemmRequest,
    _g5_tile_trait,
    apply_split_k,
    big_grid_tile_trait,
    dtl_big_grid_body,
    dtl_pingpong_admit,
    dtl_pingpong_sweep_variants,
    dtl_pingpong_tile_trait,
    dtl_ring_pad_admit,
    dtl_ring_pad_tile_trait,
    dtl_ring_small_admit,
    dtl_ring_small_sweep_variants,
    dtl_ring_small_tile_trait,
    g1_adapt_spec,
    g1_decode_tile_trait,
    g1_gemm_signature,
    g1_pad_fallback_admit,
    g1_pad_tile_trait,
    g1_ring_any_admit,
    g1_ring_any_retile,
    g1_ring_any_uses_pad_ring,
    g1_sweep_filter,
    g5_vgpr_admit,
    g5_vgpr_sweep_tile_traits,
    g5_vgpr_tile_trait,
    native_any_admit,
    native_layout_spec,
    persistent_grid,
    r3_kproxy_dispatch,
    r3_qgeo_spec,
    rcr_request_errors,
    rilv_admits,
    rilv_pad_admits,
    rilv_pad_tile_trait,
    rilv_shortk_admits,
    rilv_shortk_tile_trait,
    rilv_spec_tile_trait,
    ring_any_first_admit,
    universal_fallback_tile_trait,
)
from .skinny import (
    R3_RING_SPLIT_ARCHES,
    R3_RING_SPLIT_PRIORITY,
    RING_ANY_PRIORITY,
    make_selected_skinny_candidate,
    make_skinny_candidate,
    r3_ring_split_admit,
    r3_ring_split_spec,
    ring_small_any_admit,
    ring_small_any_spec,
)
from .support import (
    request_shape_supported,
    universal_spec_supported,
)

__all__ = ["KPROXY_SPEC_ID", "UNIVERSAL_GEMM_ALGORITHM", "RcrGemmFamily", "grid"]

UNIVERSAL_GEMM_ALGORITHM = "universal_gemm"
# the spec_id a K-proxy pick (``common.R3_KPROXY``) reports
KPROXY_SPEC_ID = "cdna_kproxy"
# the decode candidate competes only for skinny (decode/GEMV) M
DECODE_M_MAX = 32

SpecFn = Callable[[GemmRequest, str], UniversalGemmSpec]


def grid(spec: UniversalGemmSpec, req: OperatorRequest) -> tuple[int, int, int]:
    """The launch grid of a UniversalGemm ``spec`` for ``req``."""
    t = spec.tile
    assert isinstance(req, GemmRequest)
    # the launch shape must fit the body (request_shape_supported already
    # routes such requests elsewhere; this guards direct users of the spec)
    check_launch_shape(spec, req.M, req.N, req.K)
    if spec.trait.persistent_ctas:
        # persistent tile loop: launch only the P workgroups that own tiles
        return persistent_grid(spec, req.M, req.N)
    # Split-K adds a Z dimension of ``split_k`` K-slice CTAs per (m,n) tile;
    # split_k == 1 (default) collapses to the canonical 2D grid.
    return ceil_div_grid((req.N, t.tile_n), (req.M, t.tile_m), (spec.trait.split_k, 1))


class RcrGemmFamily:
    """The RCR UniversalGemm registry and dispatch entry points of one dtype.

    ``cshuffle_tile_trait(arch)``: the CDNA cshuffle default's (tile, trait).
    ``cdna_arches`` / ``mem_arches`` / ``decode_arches``: the arch lists of the
    cshuffle, memory-bound and decode candidates. ``decode``: register the
    decode candidate at all; ``decode_layouts``: its layouts;
    ``decode_row_guard``: its padded rows load zeros (``kc_row_guard``) when
    ``common.G1_ADAPT`` is off.
    """

    def __init__(
        self,
        *,
        dtype: str,
        cshuffle_tile_trait: Callable[[str], tuple[TileSpec, TraitSpec]],
        cdna_arches: tuple[str, ...],
        mem_arches: tuple[str, ...],
        decode: bool,
        decode_arches: tuple[str, ...],
        decode_layouts: tuple[str, ...],
        decode_row_guard: bool,
    ) -> None:
        self.dtype = dtype
        self.family = f"gemm_{dtype}_rcr"
        self.abi_version = f"hipkg-gemm-{dtype}-rcr/v1"
        self.selected_name = f"universal_gemm_{dtype}_cdna_selected"
        self.selected_skinny_name = f"universal_gemm_{dtype}_cdna_selected_skinny"
        self.kproxy_name = f"universal_gemm_{dtype}_cdna_kproxy"
        self._cshuffle_tile_trait = cshuffle_tile_trait
        self._decode_row_guard = decode_row_guard
        self.registry = CandidateRegistry(
            self.family,
            dim_vocabulary=GEMM_DIM_VOCABULARY,
            require_build=True,
            require_binding=True,
        )
        self._register(
            cdna_arches=cdna_arches,
            mem_arches=mem_arches,
            decode=decode,
            decode_arches=decode_arches,
            decode_layouts=decode_layouts,
        )

    # -- request / spec ---------------------------------------------------

    def request_errors(self, req: OperatorRequest) -> list[str]:
        return rcr_request_errors(req, dtype=self.dtype)

    def make_spec(
        self, *, name: str, arch: str, tile: TileSpec, trait: TraitSpec
    ) -> UniversalGemmSpec:
        dt = self.dtype
        return UniversalGemmSpec(
            name=name,
            tile=tile,
            trait=trait,
            data=DataSpec(dtype_a=dt, dtype_b=dt, dtype_c=dt, layout="RCR"),
            wave_size=ArchTarget.from_gfx(arch).wave_size,
        )

    def _spec(
        self, req: GemmRequest, name: str, tt: tuple[TileSpec, TraitSpec]
    ) -> UniversalGemmSpec:
        return self.make_spec(name=name, arch=req.arch, tile=tt[0], trait=tt[1])

    def spec_cdna_cshuffle(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        return self._spec(req, name, self._cshuffle_tile_trait(req.arch))

    def spec_cdna_dtl_pingpong(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        # The DTL ping-pong body (see ``common.dtl_pingpong_tile_trait``):
        # 256x256 block, 16 waves, DTL + depth-1 prefetch + element swizzle +
        # A/B CACHE_ALL + chiplet swizzle (the ring form of it on gfx950).
        tt = dtl_pingpong_tile_trait(req.arch)
        big = big_grid_tile_trait(req)
        if big is not None:
            # very large grids -> the persistent AGPR interleave body or the
            # ring with chiplet wgm 4 + iglp1 (common.dtl_big_grid_body)
            tt = big
        if rilv_admits(req):
            # the 4-wave AGPR row-interleave body + nt vector epilogue
            # (``common.rilv_spec_tile_trait``)
            tt = rilv_spec_tile_trait(req)
        elif rilv_shortk_admits(req):
            # aligned short K (``common.rilv_shortk_admits``)
            tt = rilv_shortk_tile_trait(req)
        return self._spec(req, name, tt)

    def spec_cdna_vgpr(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        # the gfx942 register-staged prefetch body (``common.g5_vgpr_tile_trait``);
        # the admit hook refuses requests it does not apply to, so the fallback
        # geometry only feeds the support checks.
        tt = g5_vgpr_tile_trait(req)
        return self._spec(
            req,
            name,
            tt if tt is not None else _g5_tile_trait("256x256x64", False, False),
        )

    def sweep_cdna_vgpr(self, req: GemmRequest) -> tuple[UniversalGemmSpec, ...]:
        # the cost model's cheapest plans (the pick first); a non-RCR request
        # gets each plan's native form
        out = []
        for tt in g5_vgpr_sweep_tile_traits(req):
            s = self._spec(req, "universal_gemm_cdna_vgpr", tt)
            if str(getattr(req, "layout", "RCR")).upper() != "RCR":
                s, _ = native_layout_spec(req, s)
                if s is None:
                    continue
            out.append(s)
        return tuple(out)

    def spec_cdna_dtl_ring_small(
        self, req: GemmRequest, name: str
    ) -> UniversalGemmSpec:
        # 128x128x64 8-wave DTL ring with pad + exact DTL bounds
        # (``common.dtl_ring_small_tile_trait``) for poorly filled 256x256 waves.
        return self._spec(
            req,
            name,
            dtl_ring_small_tile_trait(req.arch, req.K, req.M, req.N, dtype=req.dtype),
        )

    def spec_cdna_ring_small_any(
        self, req: GemmRequest, name: str
    ) -> UniversalGemmSpec:
        # the small ring with pads / few-tile split-K for shapes its own
        # admission does not take (``skinny.ring_small_any_spec``)
        return ring_small_any_spec(req, self.spec_cdna_dtl_ring_small(req, name))

    def spec_cdna_ring_split(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        # the small ring split over K for few / mid-tile long-K shapes
        # (``skinny.r3_ring_split_spec``)
        return r3_ring_split_spec(req, self.spec_cdna_dtl_ring_small(req, name))

    def spec_cdna_dtl_ring_pad(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        # the 16-wave persistent ring with pad + exact DTL bounds
        # (``common.dtl_ring_pad_tile_trait``) for ragged M / N.
        tt = dtl_ring_pad_tile_trait(
            req.arch, dtl_big_grid_body(req, ragged=True) == "agpr_ilv"
        )
        if rilv_pad_admits(req):
            # the row-interleave body with the vector epilogue's branch-free
            # bounds (``common.rilv_pad_tile_trait``)
            tt = rilv_pad_tile_trait(req)
        return self._spec(req, name, tt)

    def spec_cdna_mem(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        tk = 16 if req.arch == "gfx942" else 32
        return self._spec(
            req,
            name,
            (
                TileSpec(
                    tile_m=64,
                    tile_n=128,
                    tile_k=tk,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=tk,
                ),
                TraitSpec(pipeline="mem", scheduler="intrawave", epilogue="default"),
            ),
        )

    def _spec_rdna(
        self, req: GemmRequest, name: str, tile_m: int, warp_n: int
    ) -> UniversalGemmSpec:
        return self._spec(
            req,
            name,
            (
                TileSpec(
                    tile_m=tile_m,
                    tile_n=32,
                    tile_k=16,
                    warp_m=2,
                    warp_n=warp_n,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=16,
                ),
                TraitSpec(pipeline="mem", scheduler="intrawave", epilogue="default"),
            ),
        )

    def spec_rdna_wmma(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        return self._spec_rdna(req, name, tile_m=64, warp_n=1)

    def spec_rdna_wmma_small(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        return self._spec_rdna(req, name, tile_m=32, warp_n=2)

    def spec_cdna_dtl_ring_any(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        # the ring bodies past their admission rules
        if g1_ring_any_uses_pad_ring(req):
            return self.spec_cdna_dtl_ring_pad(req, name)
        return g1_ring_any_retile(req, self.spec_cdna_dtl_ring_small(req, name))

    def spec_cdna_pad(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        # the padded fallback (``common.g1_pad_tile_trait``)
        return self._spec(req, name, g1_pad_tile_trait(req))

    def spec_cdna_decode(self, req: GemmRequest, name: str) -> UniversalGemmSpec:
        # the 16-row decode body (``common.g1_decode_tile_trait``): a padded
        # 16 x 64 tile, so a 1-4 token M is legal; the carrier of the split-K
        # heuristic, which fills the idle CUs by slicing K
        tile, trait = g1_decode_tile_trait(req.arch, self.dtype)
        if self._decode_row_guard:
            # rows past M / N load zeros (unguarded padded rows would read
            # past A / B, e.g. at 21x6144x3072 and 30x1511x6912). With G1_ADAPT
            # on, pad_row_clamp bounds those rows instead (hoisted row clamp,
            # and pad_k_fast keeps the unmasked vector loads on whole K tiles,
            # where the guarded loader masks per element); non-RCR layouts
            # always guard.
            trait = replace(trait, kc_row_guard=not _gc.G1_ADAPT)
        return self._spec(req, name, (tile, trait))

    def spec_cdna_universal_fallback(
        self, req: GemmRequest, name: str
    ) -> UniversalGemmSpec:
        # the universal padded fallback (common.UNIVERSAL_FALLBACK)
        return self._spec(
            req, name, universal_fallback_tile_trait(req.arch, req.M, req.N, req.K)
        )

    # -- candidates -------------------------------------------------------

    def make_candidate(
        self,
        *,
        name: str,
        spec_id: str,
        priority: int,
        spec_fn: SpecFn,
        arches: tuple[str, ...],
        shapes: tuple[ShapeRange, ...] = (),
        admit: (
            Callable[[GemmRequest, UniversalGemmSpec], tuple[bool, str]] | None
        ) = None,
        sweep_variants: (
            Callable[[UniversalGemmSpec, str], Sequence[UniversalGemmSpec]] | None
        ) = None,
        split_k: bool = True,
        sweep_req: Callable[[GemmRequest], Sequence[UniversalGemmSpec]] | None = None,
        layouts: tuple[str, ...] = ("RCR",),
    ) -> KernelCandidate:
        """One registered RCR UniversalGemm candidate serving ``spec_fn``."""
        dtype = self.dtype

        def support(req: OperatorRequest) -> tuple[bool, str]:
            errors = self.request_errors(req)
            if errors:
                return False, "; ".join(errors)
            assert isinstance(req, GemmRequest)
            ok, why = selector_matches(req, candidate)
            if not ok:
                return False, why
            spec = g1_adapt_spec(req, spec_fn(req, name))
            # native NN / TN / TT: the RCR body with the request's layout;
            # admission stays the RCR candidate's shape rule
            nspec, why = native_layout_spec(req, spec)
            if nspec is None:
                return False, why
            ok, why = universal_spec_supported(nspec, arch=req.arch)
            if not ok:
                return False, why
            ok, why = request_shape_supported(req, nspec)
            if not ok or admit is None:
                return ok, why
            return admit(req, spec)

        def select(req: OperatorRequest) -> UniversalGemmSpec:
            ok, why = candidate.admits(req)
            if not ok:
                raise ValueError(f"{name} does not support request: {why}")
            assert isinstance(req, GemmRequest)
            # Engage split-K for skinny/tall-N decode shapes that leave the
            # device idle; a no-op (returns the spec unchanged) for shapes that
            # already fill the device, keeping the default / square path
            # byte-identical.
            spec = g1_adapt_spec(req, spec_fn(req, name))
            if split_k:
                sk_spec = apply_split_k(req, spec)
                # a split variant the launch rules refuse keeps the admitted spec
                if sk_spec is not spec and not launch_shape_error(
                    sk_spec, req.M, req.N, req.K
                ):
                    nsk, _ = native_layout_spec(req, sk_spec)
                    if nsk is not None:
                        return nsk
            nspec, why = native_layout_spec(req, spec)
            if nspec is None:  # pragma: no cover - support() already refused
                raise ValueError(f"{name}: {why}")
            return nspec

        def sweep_space(req: OperatorRequest) -> tuple[UniversalGemmSpec, ...]:
            if not candidate.admits(req)[0]:
                return ()
            if sweep_req is not None:
                return tuple(sweep_req(req))
            if sweep_variants is not None:
                return g1_sweep_filter(req, sweep_variants(select(req), req.arch))
            return (select(req),)

        candidate = KernelCandidate(
            name=name,
            family=self.family,
            algorithm=UNIVERSAL_GEMM_ALGORITHM,
            spec_id=spec_id,
            abi_version=self.abi_version,
            priority=priority,
            capability=Capability(
                arches=arches, dtypes=(dtype,), layouts=layouts, shapes=shapes
            ),
            _supports=support,
            select_spec=select,
            signature=lambda spec: g1_gemm_signature(spec, dtype),
            grid=grid,
            block=lambda spec: (int(spec.block_size), 1, 1),
            sweep_space=sweep_space,
            build=build_universal_gemm,
            bind=lambda result, verify: gemm_rcr_binding(result, verify, dtype=dtype),
        )
        return candidate

    def _make_selected_candidate(self) -> KernelCandidate:
        # The learned selector's pick when it is not a registered candidate's
        # own spec (a sweep variant, a one-step trait mutation, or a library
        # tiling; see ``selector.py``). Opt-in: priority selection never sees
        # it; :meth:`dispatch` reaches it through ``selector.dispatch_override``,
        # and a request pinned to ``spec_id="cdna_selected"`` reselects the same
        # spec. Its sweep space is the selector's top-k (the autotune-lite
        # shortlist).
        name, dtype, registry = self.selected_name, self.dtype, self.registry

        def support(req: OperatorRequest) -> tuple[bool, str]:
            errors = self.request_errors(req)
            if errors:
                return False, "; ".join(errors)
            ok, why = selector_matches(req, candidate)
            if not ok:
                return False, why
            return _selector.selected_supports(req, registry)

        def select(req: OperatorRequest) -> UniversalGemmSpec:
            ok, why = candidate.admits(req)
            if not ok:
                raise ValueError(f"{name} does not support request: {why}")
            return _selector.selected_spec(req, registry)

        candidate = KernelCandidate(
            name=name,
            family=self.family,
            algorithm=UNIVERSAL_GEMM_ALGORITHM,
            spec_id="cdna_selected",
            abi_version=self.abi_version,
            priority=1,
            capability=Capability(
                arches=("gfx942", "gfx950"), dtypes=(dtype,), layouts=GEMM_LAYOUTS
            ),
            _supports=support,
            select_spec=select,
            signature=lambda spec: g1_gemm_signature(spec, dtype),
            grid=grid,
            block=lambda spec: (int(spec.block_size), 1, 1),
            sweep_space=lambda req: (
                _selector.selected_sweep(req, registry)
                if candidate.admits(req)[0]
                else ()
            ),
            build=build_universal_gemm,
            bind=lambda result, verify: gemm_rcr_binding(result, verify, dtype=dtype),
            opt_in=True,
        )
        return candidate

    def _kproxy_pick(self, req: GemmRequest):
        """``(candidate, spec, why)`` of the K-proxy dispatch of the ``auto``
        view of ``req`` (``common.r3_kproxy_dispatch``), or ``None``."""
        areq = replace(req, algorithm="auto", spec_id="auto")
        return r3_kproxy_dispatch(areq, self.dispatch)

    def _make_kproxy_candidate(self) -> KernelCandidate:
        # The K-proxy pick (``common.R3_KPROXY``: the pick of K rounded up to
        # 64, run at the real K with the DTL K tail). The candidate that served
        # the rounded K need not admit the real K (the selected candidate's
        # selector picks again there), so an ``auto`` dispatch reports this
        # candidate instead, and a request pinned to its spec_id reselects the
        # same spec. Opt-in: priority selection never sees it.
        name, dtype = self.kproxy_name, self.dtype

        def support(req: OperatorRequest) -> tuple[bool, str]:
            errors = self.request_errors(req)
            if errors:
                return False, "; ".join(errors)
            assert isinstance(req, GemmRequest)
            ok, why = selector_matches(req, candidate)
            if not ok:
                return False, why
            if self._kproxy_pick(req) is None:
                return False, "the K-proxy dispatch does not apply (R3_KPROXY)"
            return True, "ok"

        def select(req: OperatorRequest) -> UniversalGemmSpec:
            assert isinstance(req, GemmRequest)
            pick = self._kproxy_pick(req)
            if pick is None:
                raise ValueError(
                    f"{name} does not support request: the K-proxy dispatch "
                    "does not apply (R3_KPROXY)"
                )
            # the dispatch's geometry switch, so the registry alone reselects
            # what :meth:`dispatch` returned
            return r3_qgeo_spec(req, pick[1]) or pick[1]

        candidate = KernelCandidate(
            name=name,
            family=self.family,
            algorithm=UNIVERSAL_GEMM_ALGORITHM,
            spec_id=KPROXY_SPEC_ID,
            abi_version=self.abi_version,
            priority=1,
            capability=Capability(
                arches=R3_KPROXY_ARCHES, dtypes=(dtype,), layouts=R3_KPROXY_LAYOUTS
            ),
            _supports=support,
            select_spec=select,
            signature=lambda spec: g1_gemm_signature(spec, dtype),
            grid=grid,
            block=lambda spec: (int(spec.block_size), 1, 1),
            sweep_space=lambda req: (
                (select(req),) if candidate.admits(req)[0] else ()
            ),
            build=build_universal_gemm,
            bind=lambda result, verify: gemm_rcr_binding(result, verify, dtype=dtype),
            opt_in=True,
        )
        return candidate

    def _register(
        self,
        *,
        cdna_arches: tuple[str, ...],
        mem_arches: tuple[str, ...],
        decode: bool,
        decode_arches: tuple[str, ...],
        decode_layouts: tuple[str, ...],
    ) -> None:
        dt, reg, mk = self.dtype, self.registry, self.make_candidate
        pre = f"universal_gemm_{dt}"
        skinny = {"family": self.family, "abi_version": self.abi_version, "dtype": dt}
        reg.extend(
            (
                # register-direct split-K body for skinny / decode / small
                # few-tile problems (``skinny.SKINNY_REGION``)
                make_skinny_candidate(name=f"{pre}_cdna_skinny", **skinny),
                # few / mid-tile long-K split-K ring (gfx950), ahead of
                # gemm_skinny and the rings in its region (skinny.R3_RING_SPLIT)
                mk(
                    name=f"{pre}_cdna_ring_split",
                    spec_id="cdna_ring_split",
                    priority=R3_RING_SPLIT_PRIORITY,
                    spec_fn=self.spec_cdna_ring_split,
                    arches=R3_RING_SPLIT_ARCHES,
                    admit=native_any_admit(r3_ring_split_admit),
                    split_k=False,
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_cdna_ring_small_any",
                    spec_id="cdna_ring_small_any",
                    priority=RING_ANY_PRIORITY,
                    spec_fn=self.spec_cdna_ring_small_any,
                    arches=DTL_RING_SMALL_ARCHES,
                    admit=native_any_admit(ring_small_any_admit),
                    split_k=False,
                    layouts=GEMM_LAYOUTS,
                ),
                make_skinny_candidate(
                    name=f"{pre}_cdna_skinny_fallback", fallback=True, **skinny
                ),
                mk(
                    name=f"{pre}_cdna_vgpr",
                    spec_id="cdna_vgpr",
                    priority=G5_VGPR_PRIORITY,
                    spec_fn=self.spec_cdna_vgpr,
                    arches=G5_VGPR_ARCHES,
                    admit=g5_vgpr_admit,
                    split_k=False,
                    sweep_req=self.sweep_cdna_vgpr,
                    # NN / TN / TT natively (common.R2_VP_MN)
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_cdna_dtl_ring_small",
                    spec_id="cdna_dtl_ring_small",
                    priority=4,
                    spec_fn=self.spec_cdna_dtl_ring_small,
                    arches=DTL_RING_SMALL_ARCHES,
                    admit=dtl_ring_small_admit,
                    sweep_variants=dtl_ring_small_sweep_variants,
                    split_k=False,
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_cdna_dtl_ring_pad",
                    spec_id="cdna_dtl_ring_pad",
                    priority=6,
                    spec_fn=self.spec_cdna_dtl_ring_pad,
                    arches=DTL_RING_PAD_ARCHES,
                    admit=dtl_ring_pad_admit,
                    split_k=False,
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_cdna_dtl_pingpong",
                    spec_id="cdna_dtl_pingpong_256x256",
                    priority=5,
                    spec_fn=self.spec_cdna_dtl_pingpong,
                    arches=DTL_PINGPONG_ARCHES,
                    admit=dtl_pingpong_admit,
                    sweep_variants=dtl_pingpong_sweep_variants,
                    # Selected without split-K: the admission model compares
                    # the single-K-pass kernels it was calibrated on (see
                    # common.py).
                    split_k=False,
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_cdna_cshuffle",
                    spec_id="cdna_cshuffle_default",
                    priority=10,
                    spec_fn=self.spec_cdna_cshuffle,
                    arches=cdna_arches,
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_rdna_wmma",
                    spec_id="rdna_wmma_default",
                    priority=10,
                    spec_fn=self.spec_rdna_wmma,
                    arches=RDNA_WMMA_GEMM_ARCHES,
                ),
                mk(
                    name=f"{pre}_cdna_mem",
                    spec_id="cdna_mem_64x128",
                    priority=20,
                    spec_fn=self.spec_cdna_mem,
                    arches=mem_arches,
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_rdna_wmma_small",
                    spec_id="rdna_wmma_32x32",
                    priority=20,
                    spec_fn=self.spec_rdna_wmma_small,
                    arches=RDNA_WMMA_GEMM_ARCHES,
                ),
                mk(
                    name=f"{pre}_cdna_universal_fallback",
                    spec_id="cdna_universal_fallback",
                    priority=100,
                    spec_fn=self.spec_cdna_universal_fallback,
                    arches=UNIVERSAL_FALLBACK_ARCHES if UNIVERSAL_FALLBACK else (),
                    split_k=False,
                    layouts=GEMM_LAYOUTS,
                ),
                # where ring_small_any (priority 9) and ring_any both admit,
                # ring_any is usually the faster body: the same ring_any body
                # one priority ahead, admitted only there (MERGE_RING_ANY_FIRST)
                mk(
                    name=f"{pre}_cdna_dtl_ring_any_first",
                    spec_id="cdna_dtl_ring_any_first",
                    priority=RING_ANY_PRIORITY - 1,
                    spec_fn=self.spec_cdna_dtl_ring_any,
                    arches=DTL_RING_SMALL_ARCHES,
                    admit=native_any_admit(
                        ring_any_first_admit(
                            g1_ring_any_admit,
                            lambda: reg.get(f"{pre}_cdna_ring_small_any"),
                        )
                    ),
                    split_k=False,
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_cdna_dtl_ring_any",
                    spec_id="cdna_dtl_ring_any",
                    priority=35,
                    spec_fn=self.spec_cdna_dtl_ring_any,
                    arches=DTL_RING_SMALL_ARCHES,
                    admit=native_any_admit(g1_ring_any_admit),
                    split_k=False,
                    layouts=GEMM_LAYOUTS,
                ),
                mk(
                    name=f"{pre}_cdna_pad",
                    spec_id="cdna_pad_fallback",
                    priority=40,
                    spec_fn=self.spec_cdna_pad,
                    arches=G1_PAD_FALLBACK_ARCHES,
                    admit=g1_pad_fallback_admit,
                ),
            )
        )
        if decode:
            reg.register(
                mk(
                    name=f"{pre}_cdna_decode",
                    spec_id="cdna_decode_16x64",
                    priority=30,
                    spec_fn=self.spec_cdna_decode,
                    arches=decode_arches,
                    # only compete for skinny (decode/GEMV) M; as data the
                    # shape gate is visible to a coverage query
                    shapes=(ShapeRange("M", max=DECODE_M_MAX),),
                    layouts=decode_layouts,
                )
            )
        reg.register(self._make_selected_candidate())
        reg.register(self._make_kproxy_candidate())
        # the selector's gemm_skinny pick (another split-K degree / lever of a
        # registered skinny configuration; ``selector.SELECTOR_SKINNY``), opt-in
        reg.register(
            make_selected_skinny_candidate(
                name=self.selected_skinny_name, registry=lambda: reg, **skinny
            )
        )

    # -- dispatch ---------------------------------------------------------

    def kernel_id(
        self, req: GemmRequest, candidate: KernelCandidate, spec: UniversalGemmSpec
    ) -> KernelId:
        return KernelId(
            op="gemm",
            family=self.family,
            candidate=candidate.name,
            algorithm=candidate.algorithm,
            spec_id=candidate.spec_id,
            arch=req.arch,
            abi_version=candidate.abi_version,
            request_hash=stable_json_hash(req.normalized(), n=16),
            spec_hash=stable_json_hash(asdict(spec), n=16),
        )

    def combos(
        self, req: OperatorRequest
    ) -> tuple[tuple[KernelCandidate, UniversalGemmSpec], ...]:
        if self.request_errors(req):
            return ()
        return self.registry.combos(req)

    def sweep_space(self, req: OperatorRequest) -> Sequence[UniversalGemmSpec]:
        if self.request_errors(req):
            return ()
        return self.registry.sweep_space(req)

    def dispatch_all(self, req: GemmRequest) -> tuple[DispatchResult, ...]:
        if self.request_errors(req):
            return ()
        return self.registry.dispatch_all(req, kernel_id=self.kernel_id)

    def dispatch(
        self, req: GemmRequest, *, ranker: Ranker | None = None
    ) -> DispatchResult:
        reg = self.registry
        spec_id = normalize_selector(req.spec_id)
        # K % 64 != 0 runs the K-rounded pick with the K tail (a request
        # pinned to the K-proxy candidate gets it from the registry)
        kp = None
        if ranker is None and spec_id != KPROXY_SPEC_ID:
            kp = r3_kproxy_dispatch(req, self.dispatch)
        if kp is not None:
            candidate, spec, why = kp
            if spec_id == "auto":
                # the candidate that reselects this pick at the real K
                why = (*why, f"r3 k-proxy: rounded-K pick {candidate.name}")
                candidate = reg.get(self.kproxy_name)
        else:
            candidate = reg.select(req, ranker=ranker)
            spec = candidate.select_spec(req)
            why: tuple[str, ...] = ()
        if ranker is None and kp is None:
            # the learned selector (``selector.py``; ROCKE_GEMM_SELECTOR=0 =
            # rules only)
            candidate, spec, why = _selector.dispatch_override(
                req,
                reg,
                candidate,
                spec,
                selected_name=self.selected_name,
                selected_skinny_name=self.selected_skinny_name,
            )
        if ranker is None:
            # the 256x192 / 192x256 ring for poorly filled small-ring waves
            q = r3_qgeo_spec(req, spec)
            if q is not None:
                spec = q
                geo = f"{q.tile.tile_m}x{q.tile.tile_n}"
                why = (*why, f"r3 qgeo: {geo} ring (fewer, fuller waves)")
        kid = self.kernel_id(req, candidate, spec)
        return DispatchResult(
            request=req,
            candidate=candidate,
            spec=spec,
            kernel_id=kid,
            grid=candidate.grid(spec, req),
            block=candidate.block(spec),
            signature=tuple(candidate.signature(spec)),
            explanation=(
                f"selected {candidate.name} for {self.dtype} RCR GEMM on {req.arch}",
                f"algorithm={candidate.algorithm}",
                f"spec_id={candidate.spec_id}",
                f"spec_hash={kid.spec_hash}",
                f"request_hash={kid.request_hash}",
                *why,
            ),
        )
