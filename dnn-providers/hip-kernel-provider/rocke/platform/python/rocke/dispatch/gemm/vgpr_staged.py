# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gfx942 register-staged prefetch bodies (the ``universal_gemm_*_cdna_vgpr``
candidate): the geometry menu and its cost model, the plan-model (``g5_plan``)
picks, and their native NN / TN / TT forms. Re-exported by :mod:`.common` for
reads; set or patch a knob here (``mock.patch.object(vgpr_staged, "G5_VGPR",
False)``), where the code below reads it."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Optional, Tuple

from ...helpers.split_k import num_cus as arch_num_cus
from ...instances.common.gemm_universal import (
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
)
from .request import GemmRequest

__all__ = [
    "G5N_COMPARE_R2",
    "G5_VGPR",
    "G5_VGPR_ARCHES",
    "G5_VGPR_A_MIN",
    "G5_VGPR_DEPTH",
    "G5_VGPR_GEOS",
    "G5_VGPR_K_TAIL",
    "G5_VGPR_MIN_MN",
    "G5_VGPR_PAD_FAST_TILE",
    "G5_VGPR_PRIORITY",
    "G5_VGPR_SPLITS",
    "G5_VGPR_SPLIT_COST",
    "G5_VGPR_SPLIT_K",
    "G5_VGPR_SWEEP",
    "G5_VGPR_TRAFFIC_BW",
    "MERGE2_NATIVE_G5P",
    "MERGE2_NATIVE_G5P_COMPARE",
    "MERGE2_NATIVE_G5P_MIN_VEC",
    "MERGE2_NATIVE_G5P_TOP",
    "MERGE2_SKINNY_OVER_VGPR_WITH_MODEL",
    "R2_EXTRA_GEOS",
    "R2_NATIVE_LIN",
    "R2_VP_MN",
    "R2_VP_MN_ARCHES",
    "R2_VP_MN_COST",
    "R2_VP_MN_MICRO",
    "R2_VP_MN_MICRO_COST",
    "R2_VP_MN_SCHED",
    "R2_VP_MN_TABLE",
    "R2_VP_MN_TN_ANY_K",
    "R2_VP_MN_TRAIT",
    "R2_VP_MN_TUNED",
    "R2_VP_MN_USE_FIT",
    "R2_VP_MN_USE_TABLE",
    "R2_VP_MN_USE_TUNED",
    "R2_VP_MN_WRAP",
    "R2_VP_MN_WRAP_COST",
    "R3_NATIVE_G5P_SERIAL",
    "_G5N_BYPASS",
    "_G5P_CACHE",
    "_R2_PLAN_CACHE",
    "_g5_plan_tile_trait",
    "_g5_tile_trait",
    "_g5n_active",
    "_g5p_first_launchable",
    "_g5p_mainloop",
    "_g5p_on",
    "_g5p_ranked",
    "_old_geo_of_menu",
    "_r2_lay",
    "_r2_native_pick",
    "g5_geo_of",
    "g5_vgpr_admit",
    "g5_vgpr_cost",
    "g5_vgpr_geometry",
    "g5_vgpr_plan",
    "g5_vgpr_plans",
    "g5_vgpr_sweep_tile_traits",
    "g5_vgpr_tile_trait",
    "g5n_bypass",
    "g5n_tile_trait",
    "merge2_g5p_native_tile_trait",
    "r2_native_cost",
    "r2_native_cost_factor",
    "r2_vp_mn_form",
    "r2_vp_mn_plans",
]


# ---------------------------------------------------------------------------
# gfx942: register-staged prefetch bodies.
#
# gfx942's direct-to-LDS moves one dword per lane (a quarter of gfx950's), so
# every DTL body there issues four times the load instructions per byte. The
# ``vgpr_prefetch`` bodies load with ``buffer_load_dwordx4`` into VGPRs one or
# more K tiles ahead and write LDS from the registers (hipBLASLt's gfx942
# path). The candidate picks one geometry per request with a wave-
# quantization cost: ceil(tiles / CUs) * tile area / relative efficiency
# (fitted per geometry on gfx942 with a full-output f64 check of every timed
# kernel).
# ---------------------------------------------------------------------------

G5_VGPR = True
G5_VGPR_ARCHES = ("gfx942",)
# registry priority of the candidate. 2 puts it ahead of
# gemm_skinny (3; its region table is gfx950-fitted) on gfx942, where both
# admit min(M, N) >= G5_VGPR_MIN_MN; gemm_skinny keeps the smaller shapes.
G5_VGPR_PRIORITY = 2
# vgpr_prefetch depth of the dispatched bodies
G5_VGPR_DEPTH = 1
# name -> (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile_m, warp_tile_n,
#          warp_tile_k, acc_agpr, vgpr_prefetch mode, lds_swizzle_r,
#          relative per-tile efficiency). Mode 4 = one LDS buffer (tile_k 64 /
#          128 fit the 64 KiB LDS), mode 3 = the double buffer (tile_k 32, the
#          K % 64 == 32 fallback). The efficiencies are the fitted
#          ``eff`` of t ~ ceil(tiles / CUs) * tile_m * tile_n * (K + G5_VGPR_K0)
#          / eff over interleaved gfx942 timings (every timed kernel
#          f64-checked).
G5_VGPR_GEOS = {
    "256x256x64": (256, 256, 64, 2, 2, 16, 16, 16, True, 4, 0, (18.0, 0.0490)),
    "256x256x64w8": (256, 256, 64, 2, 4, 16, 16, 16, True, 4, 0, (13.5, 0.0415)),
    "256x224x64": (256, 224, 64, 2, 2, 16, 16, 16, True, 4, 0, (14.3, 0.0393)),
    "224x256x64": (224, 256, 64, 2, 2, 16, 16, 16, True, 4, 0, (17.3, 0.0397)),
    "256x192x64": (256, 192, 64, 2, 2, 16, 16, 16, True, 4, 0, (7.5, 0.0392)),
    "192x256x64": (192, 256, 64, 2, 2, 16, 16, 16, True, 4, 0, (10.1, 0.0392)),
    "192x256x64w8": (192, 256, 64, 2, 4, 16, 16, 16, False, 4, 0, (10.3, 0.0331)),
    "128x128x128": (128, 128, 128, 2, 2, 16, 16, 16, False, 4, 1, (4.78, 0.0151)),
    "128x128x64": (128, 128, 64, 2, 2, 16, 16, 16, False, 4, 0, (4.11, 0.0170)),
    "256x64x64": (256, 64, 64, 4, 1, 16, 16, 16, False, 4, 0, (1.18, 0.0168)),
    "64x256x64": (64, 256, 64, 1, 4, 16, 16, 16, False, 4, 0, (0.09, 0.0179)),
    "128x64x128": (128, 64, 128, 2, 2, 16, 16, 16, False, 4, 0, (3.50, 0.00904)),
    "64x128x128": (64, 128, 128, 2, 2, 16, 16, 16, False, 4, 0, (1.92, 0.00971)),
    "64x64x128": (64, 64, 128, 2, 2, 16, 16, 16, False, 4, 0, (2.42, 0.00587)),
    "128x32x128": (128, 32, 128, 4, 1, 16, 16, 16, False, 4, 0, (2.57, 0.00682)),
    "32x128x128": (32, 128, 128, 1, 4, 16, 16, 16, False, 4, 0, (2.24, 0.00681)),
    "256x256x32": (256, 256, 32, 2, 2, 16, 16, 16, True, 3, 1, (16.6, 0.0565)),
    "128x128x32": (128, 128, 32, 2, 4, 16, 16, 16, False, 3, 1, (0.95, 0.0227)),
    # 256x128 / 128x256 (4 waves, mode 4; ~320 VGPRs, no
    # spills); not planned here (R2_EXTRA_GEOS: calibration pending)
    "256x128x64": (256, 128, 64, 2, 2, 16, 16, 16, False, 4, 0, (9.0, 0.0245)),
    "128x256x64": (128, 256, 64, 2, 2, 16, 16, 16, False, 4, 0, (9.0, 0.0245)),
    "256x128x64w41": (256, 128, 64, 4, 1, 16, 16, 16, False, 4, 0, (9.0, 0.0245)),
    "128x256x64w14": (128, 256, 64, 1, 4, 16, 16, 16, False, 4, 0, (9.0, 0.0245)),
    # hipBLASLt-like non-power-of-2 tiles (2x2 waves, mode 4;
    # no spills on RCR); placeholder models until calibrated
    "320x192x64": (320, 192, 64, 2, 2, 16, 16, 16, True, 4, 0, (16.88, 0.0459)),
    "192x320x64": (192, 320, 64, 2, 2, 16, 16, 16, True, 4, 0, (16.88, 0.0459)),
    "256x160x64": (256, 160, 64, 2, 2, 16, 16, 16, True, 4, 0, (11.25, 0.0306)),
    "160x256x64": (160, 256, 64, 2, 2, 16, 16, 16, True, 4, 0, (11.25, 0.0306)),
    "160x192x64": (160, 192, 64, 2, 2, 16, 16, 16, False, 4, 0, (8.44, 0.0230)),
    "192x160x64": (192, 160, 64, 2, 2, 16, 16, 16, False, 4, 0, (8.44, 0.0230)),
    "128x160x64": (128, 160, 64, 2, 2, 16, 16, 16, False, 4, 0, (5.62, 0.0153)),
    "160x128x64": (160, 128, 64, 2, 2, 16, 16, 16, False, 4, 0, (5.62, 0.0153)),
    "128x96x64": (128, 96, 64, 2, 2, 16, 16, 16, False, 4, 0, (3.38, 0.0092)),
    "96x128x64": (96, 128, 64, 2, 2, 16, 16, 16, False, 4, 0, (3.38, 0.0092)),
    "96x96x64": (96, 96, 64, 2, 2, 16, 16, 16, False, 4, 0, (2.53, 0.0069)),
    "320x128x64": (320, 128, 64, 2, 2, 16, 16, 16, True, 4, 0, (11.25, 0.0306)),
    "128x320x64": (128, 320, 64, 2, 2, 16, 16, 16, True, 4, 0, (11.25, 0.0306)),
    "192x192x64": (192, 192, 64, 2, 2, 16, 16, 16, True, 4, 0, (10.12, 0.0276)),
    "64x96x128": (64, 96, 128, 2, 2, 16, 16, 16, False, 4, 0, (2.50, 0.0046)),
    "96x64x128": (96, 64, 128, 2, 2, 16, 16, 16, False, 4, 0, (2.50, 0.0046)),
    "96x96x128": (96, 96, 128, 2, 2, 16, 16, 16, False, 4, 0, (2.53, 0.0069)),
    "128x96x128": (128, 96, 128, 2, 2, 16, 16, 16, False, 4, 0, (3.38, 0.0092)),
    "96x128x128": (96, 128, 128, 2, 2, 16, 16, 16, False, 4, 0, (3.38, 0.0092)),
}
# geometries g5_vgpr_plan(s) never plan: their cost models are placeholders
# until calibrated (the plan model's menu names them on its own)
R2_EXTRA_GEOS = (
    "256x128x64",
    "128x256x64",
    "256x128x64w41",
    "128x256x64w14",
    "320x192x64",
    "192x320x64",
    "256x160x64",
    "160x256x64",
    "160x192x64",
    "192x160x64",
    "128x160x64",
    "160x128x64",
    "128x96x64",
    "96x128x64",
    "96x96x64",
    "320x128x64",
    "128x320x64",
    "192x192x64",
    "64x96x128",
    "96x64x128",
    "96x96x128",
    "128x96x128",
    "96x128x128",
)
# the last field: the per-tile time model (a fixed term and b per K element,
# both in microseconds): one wave of tiles takes a + b * slice_K, fitted per
# geometry on gfx942 interleaved timings with every timed kernel f64-checked
# smallest M / N the candidate takes (skinny / decode shapes go elsewhere)
G5_VGPR_MIN_MN = 16
# split-K for grids that leave most CUs idle (``select_split_k`` with the
# arch's CU count as the CTA target); the slices are whole tiles
G5_VGPR_SPLIT_K = True
G5_VGPR_SPLITS = (2, 4, 8, 16)
# sweep space of the candidate: the N cheapest plans of the cost model
G5_VGPR_SWEEP = 6
# split-K extra cost in microseconds: (fixed: zero-fill + f32 -> 16-bit pass
# + launches, per byte of f32 partial traffic)
G5_VGPR_SPLIT_COST = (4.0, 2.5e-6)
# smallest per-wave fixed time (microseconds; the fitted intercepts of the
# wide-tile bodies fall below it where only short K was fitted) and the
# operand-traffic ceiling (bytes per microsecond; the fitted envelope of the
# L2 / MALL-fed streaming rate on gfx942)
G5_VGPR_A_MIN = 2.5
G5_VGPR_TRAFFIC_BW = 9.0e6
# K % tile_k != 0 (K % 8 == 0): the body masks the tail tile's columns past K
# (``pad_k`` on the vgpr_prefetch body; no split-K then)
G5_VGPR_K_TAIL = True
# pad_fast_tile on the padded bodies (off: it doubles the epilogue, and the
# 256-accumulator bodies then exceed the comgr compile budget)
G5_VGPR_PAD_FAST_TILE = False


def _g5_tile_trait(geo: str, pad_m: bool, pad_n: bool) -> tuple[TileSpec, TraitSpec]:
    tm, tn, tk, wm, wn, wtm, wtn, wtk, agpr, mode, swr, _eff = G5_VGPR_GEOS[geo]
    tile = TileSpec(
        tile_m=tm,
        tile_n=tn,
        tile_k=tk,
        warp_m=wm,
        warp_n=wn,
        warp_k=1,
        warp_tile_m=wtm,
        warp_tile_n=wtn,
        warp_tile_k=wtk,
    )
    trait = TraitSpec(
        pipeline="compv4",
        scheduler="intrawave",
        epilogue="default",
        ab_double_buffer=mode != 4,
        chiplet_swizzle=True,
        chiplet_wgm=8,
        chiplet_chunk_size=64,
        lds_swizzle=True,
        lds_swizzle_r=swr,
        acc_agpr=agpr,
        vgpr_prefetch=mode,
        vgpr_prefetch_depth=G5_VGPR_DEPTH,
        pad_m=pad_m,
        pad_n=pad_n,
        pad_fast_tile=G5_VGPR_PAD_FAST_TILE and (pad_m or pad_n),
    )
    return tile, trait


def g5_vgpr_cost(
    M: int, N: int, K: int, arch: str, geo: str, split_k: int = 1
) -> float:
    """Modelled time (microseconds) of ``geo`` with ``split_k`` K slices for
    ``M x N x K``: waves of tiles x (a + b * slice K), plus the split-K cost
    (``G5_VGPR_SPLIT_COST``)."""
    tm, tn, tk, (a, b) = (G5_VGPR_GEOS[geo][i] for i in (0, 1, 2, -1))
    cus = arch_num_cus(arch)
    tiles = -(-M // tm) * -(-N // tn)
    ks = -(-K // (tk * split_k)) * tk
    cost = -(-(tiles * split_k) // cus) * (max(a, G5_VGPR_A_MIN) + b * ks)
    # operand traffic floor: every tile streams (tile_m + tile_n) x K elements
    cost = max(cost, tiles * split_k * (tm + tn) * ks * 2 / G5_VGPR_TRAFFIC_BW)
    if split_k > 1:
        fixed, per_byte = G5_VGPR_SPLIT_COST
        cost += fixed + per_byte * M * N * 4 * split_k
    return cost


def g5_vgpr_plan(M: int, N: int, K: int, arch: str) -> Optional[tuple[str, int]]:
    """(geometry, split_k) of least modelled cost (None: no geometry applies)."""
    best, best_cost = None, None
    for name, g in G5_VGPR_GEOS.items():
        tk = g[2]
        if name in R2_EXTRA_GEOS:
            continue
        if K % tk and (not G5_VGPR_K_TAIL or K % 8):
            continue
        splits = [1]
        if G5_VGPR_SPLIT_K and not K % tk:
            splits += [s for s in G5_VGPR_SPLITS if K % (s * tk) == 0]
        for s in splits:
            cost = g5_vgpr_cost(M, N, K, arch, name, s)
            if best_cost is None or cost < best_cost:
                best, best_cost = (name, s), cost
    return best


def g5_vgpr_plans(M: int, N: int, K: int, arch: str, any_k_tail: bool = False) -> list:
    """Every applicable (cost, geometry, split_k), cheapest first
    (``any_k_tail``: the K tail for any K, the native TN form whose
    operands are both MN-contiguous)."""
    out = []
    for name, g in G5_VGPR_GEOS.items():
        tk = g[2]
        if name in R2_EXTRA_GEOS:
            continue
        if K % tk and (not G5_VGPR_K_TAIL or (K % 8 and not any_k_tail)):
            continue
        splits = [1]
        if G5_VGPR_SPLIT_K and not K % tk:
            splits += [s for s in G5_VGPR_SPLITS if K % (s * tk) == 0]
        for s in splits:
            out.append((g5_vgpr_cost(M, N, K, arch, name, s), name, s))
    return sorted(out)


def g5_vgpr_sweep_tile_traits(req: GemmRequest) -> list:
    """The ``G5_VGPR_SWEEP`` cheapest (tile, trait) of the cost model (the
    candidate's sweep space: a registry sweep / the dispatcher sweep measures
    them next to the pick)."""
    if (
        not G5_VGPR
        or req.arch not in G5_VGPR_ARCHES
        or min(req.M, req.N) < G5_VGPR_MIN_MN
    ):
        return []
    if _g5p_on(req):
        from .g5_plan import plan_tile_trait

        return [
            plan_tile_trait(p, req.M, req.N, req.K)
            for _t, p in _g5p_ranked(req)
            if p.geo != "skinny"
        ][:G5_VGPR_SWEEP]
    out = []
    if _r2_lay(req) != "RCR" and _g5n_active(req):
        # the native-form model's best plans (distinct bodies)
        from . import g5_native as _gn
        from .g5_plan import plan_tile_trait

        seen = []
        for _u, p, _f in _gn.rank_native(req):
            if p not in seen:
                seen.append(p)
        return [plan_tile_trait(p, req.M, req.N, req.K) for p in seen][:G5_VGPR_SWEEP]
    if _r2_lay(req) != "RCR":
        # the cheapest plans that have a native form
        if not (R2_VP_MN and req.arch in R2_VP_MN_ARCHES):
            return []
        for _c, geo, s in r2_vp_mn_plans(req)[:G5_VGPR_SWEEP]:
            out.append(_g5_plan_tile_trait(req, geo, s))
        return out
    for _c, geo, s in g5_vgpr_plans(req.M, req.N, req.K, req.arch)[:G5_VGPR_SWEEP]:
        tm, tn, tk = G5_VGPR_GEOS[geo][0], G5_VGPR_GEOS[geo][1], G5_VGPR_GEOS[geo][2]
        tile, trait = _g5_tile_trait(geo, bool(req.M % tm), bool(req.N % tn))
        if req.K % tk:
            trait = replace(trait, pad_k=True)
        elif s > 1:
            trait = replace(trait, split_k=s, pad_fast_tile=False)
        out.append((tile, trait))
    return out


def g5_vgpr_geometry(M: int, N: int, K: int, arch: str) -> Optional[str]:
    """The geometry of :func:`g5_vgpr_plan` (None: no geometry applies)."""
    plan = g5_vgpr_plan(M, N, K, arch)
    return plan[0] if plan else None


# NN / TN / TT through the native form of the gfx942 register-staged plan
# model's RCR pick (g5_plan's full geometry menu) instead of the cheapest
# fitted plan of the smaller geometry menu (r2_vp_mn_plans), for the layouts
# listed (data layouts; () = off). On for RRR and CCR, where the plan model's
# pick is the faster one; TN (CRR) keeps the fitted plan.
# MERGE2_NATIVE_G5P_TOP = how many of the plan model's ranked plans are tried
# for a launchable native form.
MERGE2_NATIVE_G5P: Tuple[str, ...] = ("RRR", "CCR")
MERGE2_NATIVE_G5P_TOP = 4
# the plan model's 8-wave 256x192 / 192x256 bodies only have
# 2-element MN loads in their native form (mn_vec 2) and run much slower
# than the fitted-menu form / the pre-pass on large NN / TT shapes. Guards: forms
# below MERGE2_NATIVE_G5P_MIN_VEC elements per MN load are
# skipped, and with MERGE2_NATIVE_G5P_COMPARE the plan-model form is taken only
# when its modelled time (calibrated plan-model time of the RCR body x
# r2_native_cost_factor, plan._g5p_native_est) beats the fitted-menu plan's.
MERGE2_NATIVE_G5P_MIN_VEC = 4
MERGE2_NATIVE_G5P_COMPARE = True
# the plan model's in-launch split-K plans (split_k_serial 2;
# its top plans for few-tile long-K shapes) also serve NN / TN / TT through
# their native forms (fuzzed with VMM guard pages, every output checked).
# On gfx942 few-tile long-K shapes the native serial-split forms ran faster
# than the fitted-menu picks. False: skip them (atomic split only).
R3_NATIVE_G5P_SERIAL = True


def merge2_g5p_native_tile_trait(
    req: GemmRequest,
) -> Optional[tuple[TileSpec, TraitSpec]]:
    """The RCR (tile, trait) of the best-ranked plan-model plan of ``req``'s
    RCR view whose native form launches for ``req`` (None: none / model off)."""
    rreq = replace(req, layout="RCR", trans_a=False, trans_b=True)
    if not _g5p_on(rreq):
        return None
    from ...instances.common.gemm_universal import DataSpec
    from .g5_plan import plan_tile_trait

    dt = str(getattr(req, "dtype", "fp16"))
    dt = dt if dt in ("fp16", "bf16") else "fp16"
    plans = [p for _t, p in _g5p_ranked(rreq, mainloop=False) if p.geo != "skinny"]
    for p in plans[: max(1, int(MERGE2_NATIVE_G5P_TOP))]:
        tile, trait = plan_tile_trait(p, int(req.M), int(req.N), int(req.K))
        if int(getattr(trait, "split_k_serial", 0)) and not R3_NATIVE_G5P_SERIAL:
            continue  # knob off: native forms with the atomic split only
        spec = UniversalGemmSpec(
            name="merge2_probe",
            tile=tile,
            trait=trait,
            data=DataSpec(dtype_a=dt, dtype_b=dt, dtype_c=dt, layout="RCR"),
            wave_size=64,
        )
        f = r2_vp_mn_form(req, spec)
        if f is None or int(f.trait.mn_vec) < int(MERGE2_NATIVE_G5P_MIN_VEC):
            continue
        if MERGE2_NATIVE_G5P_COMPARE:
            from .plan import _g5p_native_est

            class _R:  # the dispatch-result view _g5p_native_est reads
                pass

            res = _R()
            res.spec = f
            est = _g5p_native_est(req, res)
            ref = r2_vp_mn_plans(req)
            if est is None or (ref and ref[0][0] <= est):
                return None
        return tile, trait
    return None


# gfx942 NN / TN / TT: the learned native-form model over the
# plan-model menu (``g5_native``). The dispatcher takes the model's best
# native form unless the fitted native pick (MERGE2_NATIVE_G5P / the fitted
# 18-geometry plans) is predicted faster by the same model; G5N_COMPARE_R2 =
# False takes the model's best form without that comparison.
G5N_COMPARE_R2 = True
# >0 while the fitted native pick is computed in this context (the model
# bypassed); a context variable, so other threads keep the model
_G5N_BYPASS: ContextVar[int] = ContextVar("_G5N_BYPASS", default=0)


@contextmanager
def g5n_bypass():
    """Bypass the native-form model (``g5_native``) for the block, in this
    context only."""
    token = _G5N_BYPASS.set(_G5N_BYPASS.get() + 1)
    try:
        yield
    finally:
        _G5N_BYPASS.reset(token)


def _g5n_active(req: GemmRequest) -> bool:
    if _G5N_BYPASS.get():
        return False
    from . import g5_native as _gn

    return _gn.active(req)


def _r2_native_pick(req: GemmRequest) -> Optional[UniversalGemmSpec]:
    """The fitted native pick's form for ``req`` (the model bypassed)."""
    from ...instances.common.gemm_universal import DataSpec

    with g5n_bypass():
        tt = None
        if _r2_lay(req) in tuple(MERGE2_NATIVE_G5P):
            tt = merge2_g5p_native_tile_trait(req)
        if tt is None:
            plans = r2_vp_mn_plans(req)
            if not plans:
                return None
            tt = _g5_plan_tile_trait(req, plans[0][1], plans[0][2])
        dt = str(getattr(req, "dtype", "fp16"))
        dt = dt if dt in ("fp16", "bf16") else "fp16"
        spec = UniversalGemmSpec(
            name="r2_pick",
            tile=tt[0],
            trait=tt[1],
            data=DataSpec(dtype_a=dt, dtype_b=dt, dtype_c=dt, layout="RCR"),
            wave_size=64,
        )
        return r2_vp_mn_form(req, spec)


def g5n_tile_trait(req: GemmRequest) -> Optional[tuple[TileSpec, TraitSpec]]:
    """The RCR (tile, trait) of the native-form model's best plan for the
    non-RCR ``req`` (None: no scored form, or the fitted native pick is
    predicted faster -- the caller then takes that path)."""
    from . import g5_native as _gn
    from .g5_plan import plan_tile_trait

    best = _gn.best_form(req)
    if best is None:
        return None
    if G5N_COMPARE_R2:
        r2 = _r2_native_pick(req)
        if r2 is not None:
            t_r2 = _gn.predict_spec(req, r2)
            if t_r2 is not None and best[0] * float(_gn.G5N_MARGIN) > t_r2:
                return None
    return plan_tile_trait(best[1], int(req.M), int(req.N), int(req.K))


def g5_vgpr_tile_trait(req: GemmRequest) -> Optional[tuple[TileSpec, TraitSpec]]:
    """The register-staged body for ``req`` (None when not applicable)."""
    if not G5_VGPR or req.arch not in G5_VGPR_ARCHES:
        return None
    if min(req.M, req.N) < G5_VGPR_MIN_MN:
        return None
    if _r2_lay(req) != "RCR":
        # the cheapest plan with a native NN / TN / TT form
        if not (R2_VP_MN and req.arch in R2_VP_MN_ARCHES):
            return None
        if _g5n_active(req):
            tt = g5n_tile_trait(req)
            if tt is not None:
                return tt
        if _r2_lay(req) in tuple(MERGE2_NATIVE_G5P):
            tt = merge2_g5p_native_tile_trait(req)
            if tt is not None:
                return tt
        plans = r2_vp_mn_plans(req)
        if not plans:
            return None
        return _g5_plan_tile_trait(req, plans[0][1], plans[0][2])
    if _g5p_on(req):
        from . import g5_plan as _gp

        g5 = [p for _t, p in _g5p_ranked(req) if p.geo != "skinny"]
        if not g5:
            return None
        if _gp.G5P_LAUNCHABLE_TOP > 1:
            # the best-ranked plan the launch contract accepts
            # (a padded geometry with operand bytes >= 2^31 is refused by
            # launch_shape_error; without this the whole candidate is refused)
            tt = _g5p_first_launchable(req, g5[: _gp.G5P_LAUNCHABLE_TOP])
        else:
            tt = _gp.plan_tile_trait(g5[0], req.M, req.N, req.K)
        return _g5p_mainloop(req, tt) if tt is not None else None
    plan = g5_vgpr_plan(req.M, req.N, req.K, req.arch)
    if plan is None:
        return None
    geo, split_k = plan
    tm, tn, tk = G5_VGPR_GEOS[geo][0], G5_VGPR_GEOS[geo][1], G5_VGPR_GEOS[geo][2]
    tile, trait = _g5_tile_trait(geo, bool(req.M % tm), bool(req.N % tn))
    if req.K % tk:
        trait = replace(trait, pad_k=True)
    elif split_k > 1:
        trait = replace(trait, split_k=split_k, pad_fast_tile=False)
    return tile, trait


def _g5p_mainloop(req: GemmRequest, tt: tuple) -> tuple:
    """The main-loop traits of ``g5_plan.G5P_MAINLOOP`` on a
    single-LDS-buffer (mode 4) RCR plan, when the result passes is_valid_spec
    and the launch contract (``vp_release_atoms`` clipped to the tile's K atoms
    - 1); otherwise the plan unchanged. Empty dict = off."""
    from ...instances.common.gemm_universal import (
        DataSpec,
        is_valid_spec,
        launch_shape_error,
    )
    from . import g5_plan as _gp

    knobs = dict(_gp.G5P_MAINLOOP or {})
    tile, trait = tt
    if not knobs or int(trait.vgpr_prefetch) != 4:
        return tt
    if not _gp.mainloop_applies(tile, trait, req.M, req.N, req.K):
        return tt
    ka = tile.tile_k // max(1, tile.warp_tile_k)
    if "vp_release_atoms" in knobs:
        knobs["vp_release_atoms"] = max(1, min(int(knobs["vp_release_atoms"]), ka - 1))
    new = replace(trait, **knobs)
    dt = str(req.dtype)
    spec = UniversalGemmSpec(
        name="g5p_ml",
        tile=tile,
        trait=new,
        data=DataSpec(dtype_a=dt, dtype_b=dt, dtype_c=dt, layout="RCR"),
    )
    if not is_valid_spec(spec, arch=req.arch)[0] or launch_shape_error(
        spec, req.M, req.N, req.K
    ):
        return tt
    return tile, new


def _g5p_first_launchable(req: GemmRequest, plans: list) -> Optional[tuple]:
    """(tile, trait) of the first of ``plans`` whose RCR spec passes the launch
    contract for ``req`` (else the first plan's: the admission refuses it)."""
    from ...instances.common.gemm_universal import DataSpec, launch_shape_error
    from .g5_plan import plan_tile_trait

    dt = str(req.dtype)
    first = None
    for p in plans:
        tile, trait = plan_tile_trait(p, req.M, req.N, req.K)
        if first is None:
            first = (tile, trait)
        spec = UniversalGemmSpec(
            name="g5p_probe",
            tile=tile,
            trait=trait,
            data=DataSpec(dtype_a=dt, dtype_b=dt, dtype_c=dt, layout="RCR"),
        )
        if not launch_shape_error(spec, req.M, req.N, req.K):
            return tile, trait
    return first


# the region rule (gemm_skinny ahead of the register-staged body for small min(M, N),
# skinny.SKINNY_OVER_VGPR) and the learned gfx942 plan model (which ranks the gemm_skinny
# plan among the register-staged plans, g5_plan.G5P_SKINNY_ARB) both arbitrate the two on
# gfx942 RCR. Default: the model decides when it is on; True = the region rule applies too.
MERGE2_SKINNY_OVER_VGPR_WITH_MODEL = False


def g5_vgpr_admit(req: GemmRequest, spec: UniversalGemmSpec) -> tuple[bool, str]:
    from ...instances.common.gemm_universal import launch_shape_error

    if g5_vgpr_tile_trait(req) is None:
        return False, (
            f"g5 register-staged body: not applicable to {req.M}x{req.N}x{req.K} "
            f"on {req.arch} (G5_VGPR={G5_VGPR}, min(M, N) >= {G5_VGPR_MIN_MN}, "
            "K a multiple of a geometry's tile_k)"
        )
    if _r2_lay(req) != "RCR":
        # the launch rules of the native form
        if r2_vp_mn_form(req, spec) is None:
            return False, f"layout {_r2_lay(req)}: no launchable vp_mn form"
        from .skinny import skinny_native_over_vgpr

        if skinny_native_over_vgpr(req):
            return False, "gemm_skinny serves it (skinny.SKINNY_OVER_VGPR_NATIVE)"
        return True, "ok"
    err = launch_shape_error(spec, req.M, req.N, req.K)
    if err:
        return False, err
    if _g5p_on(req):
        from . import g5_plan as _gp

        r = _g5p_ranked(req)
        if _gp.G5P_SKINNY_ARB and r and r[0][1].geo == "skinny":
            g5t = next((t for t, p in r if p.geo != "skinny"), None)
            if g5t is None or math.log(g5t / r[0][0]) > _gp.G5P_SKINNY_MARGIN:
                return False, (
                    "g5 register-staged body steps aside: the gfx942 plan model "
                    "predicts the gemm_skinny plan faster"
                )
    if not _g5p_on(req) or MERGE2_SKINNY_OVER_VGPR_WITH_MODEL:
        # the region rule (skinny.SKINNY_OVER_VGPR); with the gfx942 plan model on,
        # the model arbitrates (above) unless MERGE2_SKINNY_OVER_VGPR_WITH_MODEL
        from .skinny import skinny_takes_over_vgpr

        if skinny_takes_over_vgpr(req):
            return False, "gemm_skinny serves it (skinny.SKINNY_OVER_VGPR)"
    return True, "ok"


# gfx942 NT: the register-staged plan of the geometry menu and the
# learned plan model (``g5_plan``); cached per request and knob state
_G5P_CACHE: dict = {}


def _g5p_on(req: GemmRequest) -> bool:
    from . import g5_plan as _gp

    return (
        _gp.G5P_ON
        and req.arch in _gp.G5P_ARCHES
        and str(getattr(req, "layout", "RCR")).upper() == "RCR"
        and bool(_gp.load_menu(req.arch))
    )


def _g5p_ranked(req: GemmRequest, mainloop: Optional[bool] = None) -> list:
    """(predicted time, G5Plan) of the register-staged plans for ``req`` cheapest first, with
    the gemm_skinny plan ranked among them when that candidate admits the
    request (``G5P_SKINNY_ARB``). ``mainloop``: rank with the main-loop scale
    (``g5_plan.G5P_MAINLOOP_SCALE``; default: an RCR request; the native forms
    run without the main-loop traits)."""
    from . import g5_plan as _gp

    knobs = (
        _gp.G5P_SPLITS, _gp.G5P_SERIAL_MODES, _gp.G5P_SPLIT_MAX_WAVES,
        _gp.G5P_PRESELECT, _gp.G5P_MODEL, _gp.G5P_SKINNY_ARB,
        tuple(sorted(_gp.G5P_SPLIT_COST.items())), _gp.G5P_TRAFFIC_BW,
        _gp.G5P_VP_UNROLL_MAX_ACC, _gp.G5P_VP_UNROLL_SCALE,
        tuple(sorted(dict(_gp.G5P_MAINLOOP or {}).items())), _gp.G5P_MAINLOOP_SCALE,
        _gp.G5P_MAINLOOP_MIN_KTILES, _gp.G5P_MAINLOOP_MIN_ACC, _gp.G5P_MAINLOOP_MAX_ACC,
        tuple(_gp.G5P_MAINLOOP_WAVES), _gp.G5P_MAINLOOP_MIN_KATOMS,
    )  # fmt: skip
    # the main-loop traits (and their ranking scale) are RCR-only
    ml = (_r2_lay(req) == "RCR") if mainloop is None else bool(mainloop)
    key = (int(req.M), int(req.N), int(req.K), str(req.dtype), req.arch, knobs, ml)
    if key in _G5P_CACHE:
        return _G5P_CACHE[key]
    extra = []
    if _gp.G5P_SKINNY_ARB and _gp.G5P_MODEL:
        from .skinny import SKINNY_DISPATCH, skinny_admit_region, skinny_plan

        try:
            if SKINNY_DISPATCH and skinny_admit_region(req)[0]:
                extra.append(_gp.G5Plan("skinny", skinny=skinny_plan(req)))
        except ValueError:  # no skinny plan: g5 decides alone
            extra = []
    out = _gp.rank_plans(
        req.M, req.N, req.K, str(req.dtype), req.arch, extra, mainloop=ml
    )
    if len(_G5P_CACHE) > 4096:
        _G5P_CACHE.clear()
    _G5P_CACHE[key] = out
    return out


# ---------------------------------------------------------------------------
# gfx942: native NN / TN / TT in the register-staged body
# ---------------------------------------------------------------------------
# The register-staged candidate (universal_gemm_*_cdna_vgpr) serves the non-RCR layouts
# itself: an MN-contiguous operand is read as micro-blocks of vp_mn_kv K rows
# x mn_vec M / N elements and transposed in registers into the K-contiguous
# LDS tile (TraitSpec.vp_mn_kv; gfx942 has no ds_read_b64_tr_b16). False: the
# candidate stays RCR-only (non-RCR requests take the other candidates'
# native forms).
R2_VP_MN = True
R2_VP_MN_ARCHES = ("gfx942",)
# (vp_mn_kv, mn_vec) micro-blocks, preferred first (the first one the tile,
# the thread count and the leading dimension admit)
R2_VP_MN_MICRO = (
    (8, 8),
    (8, 4),
    (4, 8),
    (4, 4),
    (8, 2),
    (2, 8),
    (4, 2),
    (2, 4),
    (2, 2),
)
# micro-block counts that are not a multiple of the thread count
# (TraitSpec.vp_mn_wrap: surplus threads repeat micro-blocks) after every
# whole-round micro-block (True) or never (False)
R2_VP_MN_WRAP = True
# trait settings of the native forms (the faster settings on gfx942)
R2_VP_MN_TRAIT = {"vp_mn_pipe": 1}
# scheduler per layout (both operands MN-contiguous: the default scheduler
# shuffles the AGPR accumulators in the K loop; iterative-minreg does not)
R2_VP_MN_SCHED = {"CRR": "iterative-minreg"}
# modelled time of a native form over its RCR body: per layout, and per
# micro-block size (elements)
R2_VP_MN_COST = {"RRR": 1.04, "CCR": 1.02, "CRR": 1.06}
R2_VP_MN_MICRO_COST = {64: 1.0, 32: 1.02, 16: 1.06, 8: 1.12, 4: 1.25}
R2_VP_MN_WRAP_COST = 0.5  # x the fraction of repeated micro-blocks
# TN (both operands MN-contiguous): K rows load one by one, so the K tail
# needs no K alignment (K % 8 != 0 too); False: K % 8 == 0 as for RCR
R2_VP_MN_TN_ANY_K = True
# per (layout, register-staged geometry): the fastest micro-block (vp_mn_kv,
# mn_vec; vp_mn_wrap where needed) and its time relative to the RCR body
# (geomean over a shape set per layout on gfx942, every micro-block of every
# geometry timed next to the RCR body in one process). A form with
# this micro-block gets this factor instead of the generic one above; the
# table's micro-block is tried first.
R2_VP_MN_TABLE = {
    "RRR": {
        "256x192x64": (8, 8, 1.193),
        "256x224x64": (4, 8, 1.081),
        "256x256x32": (4, 8, 1.133),
        "256x256x64": (4, 8, 1.058),
        "256x256x64w8": (4, 8, 1.248),
        "256x64x64": (4, 4, 1.179),
        "224x256x64": (4, 8, 1.055),
        "192x256x64": (4, 8, 1.073),
        "192x256x64w8": (4, 8, 1.047),
        "128x128x128": (8, 8, 1.136),
        "128x128x32": (4, 4, 1.749),
        "128x128x64": (4, 8, 1.134),
        "128x32x128": (4, 4, 1.335),
        "128x64x128": (4, 8, 1.157),
        "64x128x128": (8, 8, 1.238),
        "64x256x64": (4, 8, 1.252),
        "64x64x128": (4, 8, 1.245),
        "32x128x128": (8, 8, 1.348),
    },
    "CRR": {
        "256x192x64": (4, 8, 1.286),
        "256x224x64": (4, 8, 1.2),
        "256x256x32": (4, 8, 1.134),
        "256x256x64": (8, 8, 1.099),
        "256x256x64w8": (4, 8, 1.147),
        "256x64x64": (4, 8, 1.506),
        "224x256x64": (4, 8, 1.28),
        "192x256x64": (4, 8, 1.315),
        "192x256x64w8": (4, 8, 1.191),
        "128x128x128": (8, 8, 1.287),
        "128x128x32": (4, 4, 2.92),
        "128x128x64": (4, 8, 1.269),
        "128x32x128": (4, 8, 1.829),
        "128x64x128": (4, 8, 1.495),
        "64x128x128": (4, 8, 1.472),
        "64x256x64": (4, 8, 1.499),
        "64x64x128": (4, 8, 1.563),
        "32x128x128": (4, 8, 1.789),
    },
    "CCR": {
        "256x192x64": (4, 8, 1.078),
        "256x224x64": (4, 8, 1.066),
        "256x256x32": (4, 8, 1.128),
        "256x256x64": (4, 8, 1.049),
        "256x256x64w8": (4, 8, 1.25),
        "256x64x64": (4, 8, 1.284),
        "224x256x64": (4, 8, 1.077),
        "192x256x64": (8, 8, 1.153),
        "192x256x64w8": (4, 8, 1.11),
        "128x128x128": (8, 8, 1.135),
        "128x128x32": (4, 4, 1.719),
        "128x128x64": (4, 8, 1.142),
        "128x32x128": (8, 8, 1.369),
        "128x64x128": (8, 8, 1.26),
        "64x128x128": (4, 8, 1.152),
        "64x256x64": (4, 4, 1.177),
        "64x64x128": (4, 8, 1.261),
        "32x128x128": (4, 4, 1.306),
    },
}
R2_VP_MN_USE_TABLE = True
# successive-halving tuned forms (tune-engine SuccessiveHalving over a
# growing shape set per (layout, geometry), each config timed against the
# dispatcher's form in one process on gfx942): (micro-block, trait
# overrides, time relative to that form). The form takes
# the trait overrides and tries the micro-block first; its cost is the
# fitted model x the factor.
R2_VP_MN_TUNED = {
    ("CCR", "128x128x32"): (
        (4, 4),
        {
            "ab_double_buffer": True,
            "lds_swizzle_r": 1,
            "sched_strategy": "",
            "vgpr_prefetch": 3,
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 2,
        },
        0.898,
    ),
    ("CCR", "128x128x64"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 0,
        },
        0.922,
    ),
    ("CCR", "256x224x64"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 0,
            "vp_mn_worder": 1,
        },
        0.982,
    ),
    ("CCR", "256x256x64"): (
        (8, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 3,
        },
        0.987,
    ),
    ("CCR", "64x64x128"): (
        (4, 8),
        {
            "ab_double_buffer": True,
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vgpr_prefetch": 3,
            "vp_mn_order": 2,
            "vp_mn_pipe": 0,
            "vp_mn_worder": 1,
        },
        0.863,
    ),
    ("CRR", "192x256x64w8"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 0,
            "vp_mn_worder": 1,
        },
        0.902,
    ),
    ("CRR", "256x256x64w8"): (
        (4, 8),
        {"sched_strategy": "", "vp_mn_order": 0, "vp_mn_pipe": 1, "vp_mn_worder": 3},
        0.991,
    ),
    ("CRR", "64x128x128"): (
        (4, 8),
        {
            "lds_swizzle_r": 1,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 3,
        },
        0.737,
    ),
    ("RRR", "128x128x32"): (
        (4, 4),
        {
            "ab_double_buffer": True,
            "lds_swizzle_r": 1,
            "sched_strategy": "",
            "vgpr_prefetch": 3,
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 2,
        },
        0.929,
    ),
    ("RRR", "128x128x64"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 0,
        },
        0.915,
    ),
    ("RRR", "256x256x64"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 0,
        },
        0.984,
    ),
    ("RRR", "64x64x128"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 0,
        },
        0.792,
    ),
    # (the top configs of the targets whose halving state lost its last
    # rung, re-timed on the full shape set)
    ("CCR", "192x256x64w8"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 0,
        },
        0.941,
    ),
    ("CCR", "64x128x128"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 0,
            "vp_mn_worder": 1,
        },
        0.921,
    ),
    ("CRR", "128x128x64"): (
        (4, 8),
        {
            "sched_strategy": "iterative-minreg",
            "vp_mn_order": 2,
            "vp_mn_pipe": 0,
            "vp_mn_worder": 0,
        },
        0.85,
    ),
    ("CRR", "64x64x128"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 0,
        },
        0.67,
    ),
    ("RRR", "128x64x128"): (
        (4, 8),
        {
            "lds_swizzle_r": 0,
            "sched_strategy": "",
            "vp_mn_order": 2,
            "vp_mn_pipe": 1,
            "vp_mn_worder": 0,
        },
        0.929,
    ),
}
R2_VP_MN_USE_TUNED = True
# (fit data: r2_native_fit.py; with vp_mn_wrap where the micro-block needs it)
from .r2_native_fit import R2_NATIVE_LIN  # noqa: E402

# the fitted per (layout, geometry, micro-block) time models
# (r2_native_fit.R2_NATIVE_LIN) for the native plans' cost and micro-block
# choice; False: the RCR model x r2_native_cost_factor
R2_VP_MN_USE_FIT = True


def g5_geo_of(spec: UniversalGemmSpec) -> Optional[str]:
    """The G5_VGPR_GEOS name of a g5 body (None: not a g5 geometry)."""
    t = spec.tile
    for name, g in G5_VGPR_GEOS.items():
        if (g[0], g[1], g[2], g[3], g[4]) == (
            t.tile_m,
            t.tile_n,
            t.tile_k,
            t.warp_m,
            t.warp_n,
        ):
            return name
    return None


def _old_geo_of_menu(key: str) -> Optional[str]:
    """The G5_VGPR_GEOS name whose body is plan-model menu geometry ``key``
    ("{tm}x{tn}x{tk}_w{wm}x{wn}_m{mode}_r{swr}"), or None."""
    for name, g in G5_VGPR_GEOS.items():
        if f"{g[0]}x{g[1]}x{g[2]}_w{g[3]}x{g[4]}_m{g[9]}_r{g[10]}" == key:
            return name
    return None


def _r2_lay(req) -> str:
    return str(getattr(req, "layout", "RCR") or "RCR").upper()


def r2_vp_mn_form(
    req: GemmRequest, spec: UniversalGemmSpec
) -> Optional[UniversalGemmSpec]:
    """The native NN / TN / TT form of a g5 vgpr_prefetch spec for req
    (None: no micro-block fits the tile / thread count / leading dimension,
    or the request is RCR)."""
    from ...instances.common.gemm_universal import is_valid_spec, launch_shape_error

    lay = _r2_lay(req)
    if lay == "RCR" or not int(getattr(spec.trait, "vgpr_prefetch", 0)):
        return None
    if _g5n_active(req):
        # the native-form model's best form of this body
        from . import g5_native as _gn

        f = _gn.form_for(req, spec)
        if f is not None:
            return replace(f, name=spec.name)
    tr0 = replace(
        spec.trait,
        sched_strategy=R2_VP_MN_SCHED.get(lay, spec.trait.sched_strategy),
        **R2_VP_MN_TRAIT,
    )
    data = replace(spec.data, layout=lay)
    M, N, K = int(req.M), int(req.N), int(req.K)
    geo = g5_geo_of(spec) or ""
    order = []
    tuned = R2_VP_MN_TUNED.get((lay, geo)) if R2_VP_MN_USE_TUNED else None
    if tuned is not None and not int(spec.trait.split_k) > 1:
        tr_t = replace(tr0, **tuned[1])
        for wrap in (0, 1):
            s = replace(
                spec,
                data=data,
                trait=replace(
                    tr_t, vp_mn_kv=tuned[0][0], mn_vec=tuned[0][1], vp_mn_wrap=wrap
                ),
            )
            if is_valid_spec(s, arch=req.arch)[0] and not launch_shape_error(
                s, M, N, K
            ):
                return s
        # the tuned micro-block does not fit this leading dimension: the
        # tuned traits with the next micro-block that does
        tr0 = tr_t
    if R2_VP_MN_USE_FIT:
        # the fitted micro-blocks of this (layout, geometry), cheapest first
        # for this K (one wave's a + b * K_slice)
        ks = -(-K // (spec.tile.tile_k * int(spec.trait.split_k))) * spec.tile.tile_k
        fits = [
            (ab[0] + ab[1] * ks, mic)
            for (L_, g_, mic), ab in R2_NATIVE_LIN.items()
            if L_ == lay and g_ == geo
        ]
        order += [(mic, w) for _c, mic in sorted(fits) for w in (0, 1)]
    ent = R2_VP_MN_TABLE.get(lay, {}).get(geo) if R2_VP_MN_USE_TABLE else None
    if ent is not None:
        # the measured micro-block of this (layout, geometry)
        order += [(ent[:2], 0), (ent[:2], 1)]
    order += [
        (mic, w) for w in ((0, 1) if R2_VP_MN_WRAP else (0,)) for mic in R2_VP_MN_MICRO
    ]
    seen = set()
    for (kv, mv), wrap in order:
        if (kv, mv, wrap) in seen:
            continue
        seen.add((kv, mv, wrap))
        s = replace(
            spec,
            data=data,
            trait=replace(tr0, vp_mn_kv=kv, mn_vec=mv, vp_mn_wrap=wrap),
        )
        if is_valid_spec(s, arch=req.arch)[0] and not launch_shape_error(s, M, N, K):
            return s
    return None


def _g5_plan_tile_trait(
    req: GemmRequest, geo: str, split_k: int
) -> tuple[TileSpec, TraitSpec]:
    """The RCR (tile, trait) of g5 plan (geo, split_k) for req."""
    tm, tn, tk = G5_VGPR_GEOS[geo][0], G5_VGPR_GEOS[geo][1], G5_VGPR_GEOS[geo][2]
    tile, trait = _g5_tile_trait(geo, bool(req.M % tm), bool(req.N % tn))
    if req.K % tk:
        trait = replace(trait, pad_k=True)
    elif split_k > 1:
        trait = replace(trait, split_k=split_k, pad_fast_tile=False)
    return tile, trait


def r2_native_cost_factor(lay: str, spec: UniversalGemmSpec) -> float:
    """Modelled time of the native form spec over its RCR body."""
    t, tr = spec.tile, spec.trait
    ent = (
        R2_VP_MN_TABLE.get(lay, {}).get(g5_geo_of(spec) or "")
        if R2_VP_MN_USE_TABLE
        else None
    )
    if ent is not None and (int(tr.vp_mn_kv), int(tr.mn_vec)) == ent[:2]:
        return float(ent[2])
    f = R2_VP_MN_COST.get(lay, 1.0)
    f *= R2_VP_MN_MICRO_COST.get(int(tr.vp_mn_kv) * int(tr.mn_vec), 1.3)
    if ent is not None:
        # not the measured micro-block (the leading dimension refused it)
        f = max(f, float(ent[2]) * 1.15)
    if int(tr.vp_mn_wrap):
        a_mn, b_mn = lay[0] == "C", lay[1] == "R"
        rep = 0.0
        for is_mn, tmn in ((a_mn, t.tile_m), (b_mn, t.tile_n)):
            if is_mn:
                n = (tmn // int(tr.mn_vec)) * (t.tile_k // int(tr.vp_mn_kv))
                th = spec.block_size
                rep = max(rep, (-(-n // th) * th - n) / max(1, n))
        f *= 1.0 + R2_VP_MN_WRAP_COST * rep
    return f


def r2_native_cost(
    req: GemmRequest, geo: str, split_k: int, form: UniversalGemmSpec, rcr_cost: float
) -> float:
    """Modelled time (us) of the native form ``form`` of g5 plan (geo,
    split_k): the fitted model of its (layout, geometry, micro-block) when there
    is one (waves x (a + b * K_slice), the g5 traffic floor and split cost as
    in g5_vgpr_cost), else ``rcr_cost`` x :func:`r2_native_cost_factor`."""
    lay = _r2_lay(req)
    tr = form.trait
    ab = (
        R2_NATIVE_LIN.get((lay, geo, (int(tr.vp_mn_kv), int(tr.mn_vec))))
        if R2_VP_MN_USE_FIT
        else None
    )
    tuned = R2_VP_MN_TUNED.get((lay, geo)) if R2_VP_MN_USE_TUNED else None
    t_factor = 1.0
    if ab is not None and tuned is not None and R2_VP_MN_USE_FIT:
        # the tuning baseline was the fitted-model form: the cheapest fitted
        # micro-block for this K, x the measured tuning factor
        tk_ = G5_VGPR_GEOS[geo][2]
        ks_ = -(-int(req.K) // (tk_ * split_k)) * tk_
        cands = [
            v for (L_, g_, _m), v in R2_NATIVE_LIN.items() if L_ == lay and g_ == geo
        ]
        ab = min(cands, key=lambda v: v[0] + v[1] * ks_)
        t_factor = float(tuned[2])
    if ab is None:
        return rcr_cost * r2_native_cost_factor(lay, form)
    M, N, K = int(req.M), int(req.N), int(req.K)
    tm, tn, tk = G5_VGPR_GEOS[geo][0], G5_VGPR_GEOS[geo][1], G5_VGPR_GEOS[geo][2]
    tiles = -(-M // tm) * -(-N // tn)
    ks = -(-K // (tk * split_k)) * tk
    cost = -(-(tiles * split_k) // arch_num_cus(req.arch)) * (
        max(ab[0], G5_VGPR_A_MIN) + ab[1] * ks
    )
    cost = max(cost, tiles * split_k * (tm + tn) * ks * 2 / G5_VGPR_TRAFFIC_BW)
    if split_k > 1:
        fixed, per_byte = G5_VGPR_SPLIT_COST
        cost += fixed + per_byte * M * N * 4 * split_k
    return cost * t_factor


_R2_PLAN_CACHE: dict = {}


def r2_vp_mn_plans(req: GemmRequest) -> list:
    """Every (cost, geometry, split_k) of the g5 cost model whose body has a
    native form for the non-RCR req (cost x r2_native_cost_factor),
    cheapest first."""
    lay = _r2_lay(req)
    key = (
        int(req.M),
        int(req.N),
        int(req.K),
        req.arch,
        lay,
        str(getattr(req, "dtype", "fp16")),
        R2_VP_MN,
        R2_VP_MN_WRAP,
        tuple(R2_VP_MN_MICRO),
        tuple(sorted(R2_VP_MN_TRAIT.items())),
        tuple(sorted(R2_VP_MN_SCHED.items())),
        tuple(sorted(R2_VP_MN_COST.items())),
        tuple(sorted(R2_VP_MN_MICRO_COST.items())),
        R2_VP_MN_WRAP_COST,
        R2_VP_MN_USE_TABLE,
        R2_VP_MN_USE_FIT,
        len(R2_NATIVE_LIN),
        R2_VP_MN_TN_ANY_K,
        R2_VP_MN_USE_TUNED,
        _g5n_active(req),
        len(R2_VP_MN_TUNED),
        tuple(sorted((k, tuple(sorted(v.items()))) for k, v in R2_VP_MN_TABLE.items())),
        tuple(sorted((k, v[:3] + v[-1:]) for k, v in G5_VGPR_GEOS.items())),
        G5_VGPR_SPLIT_K,
        tuple(G5_VGPR_SPLITS),
        G5_VGPR_K_TAIL,
    )
    hit = _R2_PLAN_CACHE.get(key)
    if hit is not None:
        return list(hit)
    from ...instances.common.gemm_universal import DataSpec

    dt = str(getattr(req, "dtype", "fp16"))
    dt = dt if dt in ("fp16", "bf16") else "fp16"
    out = []
    for cost, geo, s in g5_vgpr_plans(
        req.M, req.N, req.K, req.arch, any_k_tail=lay == "CRR" and R2_VP_MN_TN_ANY_K
    ):
        tile, trait = _g5_plan_tile_trait(req, geo, s)
        spec = UniversalGemmSpec(
            name="r2_probe",
            tile=tile,
            trait=trait,
            data=DataSpec(dtype_a=dt, dtype_b=dt, dtype_c=dt, layout="RCR"),
            wave_size=64,
        )
        f = r2_vp_mn_form(req, spec)
        if f is None:
            continue
        out.append((r2_native_cost(req, geo, s, f, cost), geo, s))
    out.sort()
    if len(_R2_PLAN_CACHE) > 8192:
        _R2_PLAN_CACHE.clear()
    _R2_PLAN_CACHE[key] = tuple(out)
    return out
