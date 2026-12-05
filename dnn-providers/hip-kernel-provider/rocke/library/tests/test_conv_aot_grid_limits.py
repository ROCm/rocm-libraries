# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The implicit-GEMM AOT grid's own limits on top of spec validity.

gfx1250's LDS capacity is the hardware's 320 KB. The grid still leaves out
configurations that validate there but are not hardware-verified (forward
tiles past the old 160 KB budget) or are known to fail --verify (one dgrad
tile). These are CPU checks: no kernel is built.
"""

from __future__ import annotations

import pytest

from rocke.core.arch import ArchTarget

from kernels.conv import aot_jobs as aj

_ARCH = "gfx1250"


def _first_job(direction: str, **want):
    target = ArchTarget.from_gfx(_ARCH)
    for job in aj._direction_jobs(
        direction, _ARCH, "bf16", target, (), aj.CACHE_DGRAD_MAX_SUB_GEMMS
    ):
        if all(job.spec_kwargs.get(k) == v for k, v in want.items()):
            return job
    pytest.fail(f"no {direction} job in the {_ARCH} grid matches {want}")


def _spec_validates(job) -> bool:
    """Spec validity alone, without the grid's own limits."""
    excluded, budget = aj._AOT_EXCLUDED, aj._AOT_FWD_LDS_BUDGET
    try:
        aj._AOT_EXCLUDED, aj._AOT_FWD_LDS_BUDGET = {}, {}
        return aj._spec_is_valid(job, _ARCH, "bf16")
    finally:
        aj._AOT_EXCLUDED, aj._AOT_FWD_LDS_BUDGET = excluded, budget


def test_gfx1250_has_320_kb_of_lds():
    assert ArchTarget.from_gfx(_ARCH).lds_capacity_bytes == 320 * 1024


def test_known_failing_dgrad_tile_is_left_out():
    (entry,) = aj._AOT_EXCLUDED[(_ARCH, "dgrad")]
    job = _first_job("dgrad", **entry)
    assert _spec_validates(job)
    assert not aj._spec_is_valid(job, _ARCH, "bf16")


def test_forward_grid_keeps_the_old_lds_budget():
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec
    from kernels.common.conv_implicit_gemm import (
        ImplicitGemmConvSpec,
        implicit_gemm_lds_bytes,
    )

    data = ConvDataSpec(dtype_a="bf16", dtype_b="bf16", dtype_d="bf16")
    budget = aj._AOT_FWD_LDS_BUDGET[_ARCH]
    assert budget == 160 * 1024

    def lds(job):
        spec = ImplicitGemmConvSpec(
            problem=aj._probe_problem("fwd", job.caps), data=data, **job.spec_kwargs
        )
        return implicit_gemm_lds_bytes(spec)[0]

    over = _first_job(
        "fwd",
        tile_m=256,
        tile_n=256,
        tile_k=64,
        warp_m=2,
        warp_n=4,
        pipeline="wavelet",
        epilogue="cshuffle",
    )
    assert lds(over) > budget
    assert _spec_validates(over)
    assert not aj._spec_is_valid(over, _ARCH, "bf16")

    within = _first_job(
        "fwd", tile_m=256, tile_n=256, pipeline="mem", epilogue="cshuffle"
    )
    assert lds(within) <= budget
    assert aj._spec_is_valid(within, _ARCH, "bf16")


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_gfx950_packed_wgrad_atomics_store_two_wide(dtype):
    """gfx950's packed 16-bit split-K atomic kernels store dW one pair per lane.

    Every other wgrad kernel keeps its width: the default epilogue and the
    two-stage kernels store scalar, the split_k = 1 cshuffle kernels at the X
    width, and other arches tie dW to the X width throughout.
    """
    target = ArchTarget.from_gfx("gfx950")
    geo = next(
        g
        for g in aj._geometry_list(target, dtype, "wgrad")
        if g[:5] == (64, 64, 64, 2, 2) and g[7] == "cshuffle"
    )
    jobs = list(
        aj._wgrad_jobs("gfx950", dtype, 64, "mfma", target, (1, 2), geometries=[geo])
    )
    atomic = [
        j
        for j in jobs
        if j.spec_kwargs["split_k"] > 1 and not j.spec_kwargs["two_stage"]
    ]
    assert atomic
    for j in atomic:
        vb = j.spec_kwargs["vector_size_b"]
        assert j.spec_kwargs["vector_size_c"] == (2 if vb and vb % 2 == 0 else vb)
    for j in jobs:
        if j.spec_kwargs["split_k"] == 1:
            assert j.spec_kwargs["vector_size_c"] == j.spec_kwargs["vector_size_b"]
    assert aj._wgrad_vec_c("gfx942", dtype, "cshuffle", 8, 2, False) == 8
    assert aj._wgrad_vec_c("gfx950", dtype, "cshuffle", 8, 2, True) == 8
    assert aj._wgrad_vec_c("gfx950", "fp32", "cshuffle", 4, 2, False) == 1
    assert aj._wgrad_vec_c("gfx950", dtype, "default", 8, 2, False) == 1


@pytest.mark.parametrize("gfx", ["gfx1250", "gfx1151", "gfx1201"])
def test_wmma_wgrad_deepk_geometries_only_valid_on_their_arches(gfx):
    """The deep-K wgrad geometries survive the spec prefilter, with the
    cover's variants, on gfx1250 only: the RDNA parts lack the LDS for a
    64x64x512 16-bit tile pair (128 KB vs a 64 KB cap), and
    :func:`aj._spec_is_valid` (the validator, not a per-arch list) refuses
    every such job there.
    """
    # Hard-coded so that emptying CACHE_WGRAD_DEEPK_GEOMETRIES does not let the
    # test self-validate.
    expected = {
        (64, 64, 256, 4, 4),
        (64, 64, 512, 4, 4),
        (128, 128, 128, 4, 4),
    }
    target = ArchTarget.from_gfx(gfx)
    found: dict = {}
    for job in aj._wgrad_jobs(gfx, "fp16", 32, "wmma", target, (1,)):
        i = job.identity
        geo = (i.tile_m, i.tile_n, i.tile_k, i.warp_m, i.warp_n)
        if geo in expected and aj._spec_is_valid(job, gfx, "fp16"):
            found.setdefault(geo, set()).add(i.async_dma)
    if gfx == "gfx1250":
        assert set(found) == expected
        # On the cover: the async loop next to the synchronous one.
        assert all(v == {False, True} for v in found.values())
    else:
        assert not found


# ---------------------------------------------------------------------------
# The opt-in 3-D (NDHWC) copy of the grid (spatial_dims containing 3)
# ---------------------------------------------------------------------------


def _jobs_3d(direction: str, n_geometries: int = 6):
    """2-D and 3-D jobs of a few gfx950 fp32 geometries, as the cache walks them."""
    target = ArchTarget.from_gfx("gfx950")
    geos = aj._geometry_list(target, "fp32", direction)
    geos = geos[len(geos) // 2 : len(geos) // 2 + n_geometries]
    out = {}
    for dim in aj.SUPPORTED_SPATIAL_DIMS:
        out[dim] = list(
            aj._spatial_jobs(
                direction,
                "gfx950",
                "fp32",
                target,
                aj.CACHE_WGRAD_SPLIT_KS,
                aj.CACHE_DGRAD_MAX_SUB_GEMMS,
                spatial_dim=dim,
                geometries=geos,
            )
        )
    return out


@pytest.mark.parametrize("direction", ["fwd", "wgrad", "dgrad"])
def test_3d_jobs_are_their_own_identities(direction):
    jobs = _jobs_3d(direction)
    assert jobs[3], f"no 3-D {direction} job"
    assert all(not j.identity.is_3d for j in jobs[2])
    assert all(j.identity.is_3d and j.caps["is_3d"] for j in jobs[3])
    hashes_2d = {j.identity.stable_hash() for j in jobs[2]}
    assert not hashes_2d & {j.identity.stable_hash() for j in jobs[3]}
    valid = [j for j in jobs[3] if aj._spec_is_valid(j, "gfx950", "fp32")]
    assert valid, f"no 3-D {direction} job validates"
    for job in valid[:4]:
        assert aj.job_for_identity(job.identity).identity == job.identity
        assert aj.spec_for_job(job, "fp32").problem.is_3d


def test_3d_dgrad_is_the_tilde_binary_alone():
    jobs = _jobs_3d("dgrad")[3]
    assert all(j.caps.get("tilde") for j in jobs)
    assert all(j.identity.split_k == 1 for j in jobs)
    assert not any(
        j.identity.patch or j.identity.tap_outer_k or j.identity.dy_halo for j in jobs
    )


def test_3d_probe_mirrors_the_2d_one_in_depth():
    p = aj._probe_problem("dgrad", {"grouped": True, "tilde": True, "is_3d": True})
    assert (p.Di, p.Z, p.sD, p.pD, p.dD) == (p.Hi, p.Y, p.sH, p.pH, p.dH)


def test_count_jobs_counts_the_3d_copies():
    target = ArchTarget.from_gfx("gfx950")
    for direction in ("fwd", "wgrad", "dgrad"):
        flat = aj.count_jobs(dtype="fp32", target=target, directions=(direction,))
        both = aj.count_jobs(
            dtype="fp32", target=target, directions=(direction,), spatial_dims=(2, 3)
        )
        # 3-D wgrad jobs also get their uniform_k_decode twin, and the fp32
        # register-prefetch ones a zero-halo X image copy of that.
        halo = 0
        if direction == "wgrad":
            halo = sum(
                1
                for j in aj._spatial_jobs(
                    "wgrad", "gfx950", "fp32", target, aj.CACHE_WGRAD_SPLIT_KS, 4, 3
                )
                if j.identity.x_halo_image
            )
            assert halo
        assert both == (3 if direction == "wgrad" else 2) * flat + halo
