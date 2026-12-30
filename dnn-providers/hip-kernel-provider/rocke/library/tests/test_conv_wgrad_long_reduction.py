# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The long-reduction numerics rule of the gfx942 wgrad engine, on the host.

``dispatch.grouped_convolution.gfx942_wgrad_refused_on_long_reduction`` restates
the native pack's ``wgrad::refusedOnLongReduction``: the verdicts one term below
and at each limit, the constants against the C++ header, and the dispatcher's
own candidates, which must follow the rule. TestGfx942ConvWgradGeometry.cpp pins
the C++ side at the same boundaries.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from dispatch import grouped_convolution as gc
from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.conv.kernel_identity import KernelIdentity

_GEOMETRY_HPP = (
    Path(__file__).resolve().parents[3]
    / "src/engines/kernel_ingestor_engine/packs/Gfx942ConvWgradGeometry.hpp"
)
_SINGLE_LIMIT = gc.GFX942_SINGLE_STAGE_NUMERICS_REDUCTION
_F64_LIMIT = gc.GFX942_ACC_F64_REDUCTION


def _identity(dtype="bf16", **kw) -> KernelIdentity:
    """A single-stage gfx942 implicit-GEMM wgrad identity."""
    base = dict(
        arch="gfx942",
        direction="wgrad",
        algorithm="implicit_gemm",
        dtype_a=dtype,
        dtype_b=dtype,
        dtype_d=dtype,
        tile_m=128,
        tile_n=128,
        tile_k=64,
        warp_m=2,
        warp_n=4,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        pipeline="mem",
        epilogue="cshuffle",
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
    )
    base.update(kw)
    return KernelIdentity(**base)


def _two_stage(dtype="bf16", **kw) -> KernelIdentity:
    return _identity(
        dtype,
        epilogue="default",
        vector_size_c=1,
        split_k=2,
        two_stage=True,
        ws_replicas=8,
        **kw,
    )


def _reduction(terms: int) -> ConvProblem:
    """A pointwise problem whose reduction N * Ho * Wo is ``terms``."""
    return ConvProblem(N=terms, Hi=1, Wi=1, C=64, K=64, Y=1, X=1)


def _refused(identity: KernelIdentity, terms: int) -> bool:
    return gc.gfx942_wgrad_refused_on_long_reduction(identity, _reduction(terms))


def test_the_limits_sit_below_the_measured_failures():
    assert _SINGLE_LIMIT < 73728
    assert _F64_LIMIT < 4194304


@pytest.mark.parametrize("dtype", ("bf16", "fp16"))
@pytest.mark.parametrize("kgroup", (0, 2))
def test_the_verdict_flips_exactly_at_each_limit(dtype, kgroup):
    """The transpose-pack store changes no verdict: the sums are the same."""
    single = _identity(dtype, kgroup=kgroup)
    assert not _refused(single, _SINGLE_LIMIT - 1)
    assert _refused(single, _SINGLE_LIMIT)
    assert _refused(single, _F64_LIMIT)

    two_stage = _two_stage(dtype, kgroup=kgroup)
    assert not _refused(two_stage, _SINGLE_LIMIT)
    assert not _refused(two_stage, _F64_LIMIT - 1)
    assert _refused(two_stage, _F64_LIMIT)


@pytest.mark.parametrize("dtype", ("bf16", "fp16"))
def test_the_f64_kernels_serve_from_their_limit_on(dtype):
    f64 = replace(_two_stage(dtype), acc_f64=True)
    assert _refused(f64, 1)
    assert _refused(f64, _F64_LIMIT - 1)
    assert not _refused(f64, _F64_LIMIT)
    assert not _refused(f64, 4718592)


def test_the_reduction_is_the_batch_times_the_output_image():
    problem = ConvProblem(N=8, Hi=96, Wi=96, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    assert problem.N * problem.Ho * problem.Wo == 73728
    assert gc.gfx942_wgrad_refused_on_long_reduction(_identity(), problem)
    strided = replace(problem, sH=2, sW=2)
    assert strided.N * strided.Ho * strided.Wo < _SINGLE_LIMIT
    assert not gc.gfx942_wgrad_refused_on_long_reduction(_identity(), strided)


def test_the_constants_are_the_native_packs():
    if not _GEOMETRY_HPP.is_file():
        pytest.skip("hip-kernel-provider's pack headers are not in this tree")
    text = _GEOMETRY_HPP.read_text(encoding="utf-8")
    for name, ours in (
        ("SINGLE_STAGE_NUMERICS_REDUCTION", _SINGLE_LIMIT),
        ("ACC_F64_REDUCTION", _F64_LIMIT),
        ("TWO_STAGE_NUMERICS_CHAIN", gc.GFX942_TWO_STAGE_NUMERICS_CHAIN),
        ("TWO_STAGE_NUMERICS_MAX_SPLIT_K", gc.GFX942_TWO_STAGE_NUMERICS_MAX_SPLIT_K),
    ):
        found = re.findall(rf"constexpr int64_t {name}\s*=\s*(\d+);", text)
        assert found == [str(ours)], name


def _offered(terms: int, dtype: str) -> list[KernelIdentity]:
    request = gc.ConvGroupedRequest(
        N=terms // 1024,
        C=64,
        K=64,
        Hi=32,
        Wi=32,
        Y=1,
        X=1,
        arch="gfx942",
        direction="wgrad",
        dtype=dtype,
    )
    return [r.spec.identity for r in gc.dispatch_conv_grouped_all(request)]


@pytest.mark.parametrize("dtype", ("bf16", "fp16"))
def test_the_dispatcher_offers_what_the_engine_offers(dtype):
    """Every candidate at a length is one the rule keeps, at both sides of both
    limits, and each length keeps some: single-stage kernels only below the
    first, f32 two-stage ones only below the second, f64 ones only from it on."""
    for terms in (_SINGLE_LIMIT - 1024, _SINGLE_LIMIT, _F64_LIMIT - 1024, _F64_LIMIT):
        offered = _offered(terms, dtype)
        assert offered, terms
        assert any(not i.two_stage for i in offered) == (terms < _SINGLE_LIMIT)
        assert any(i.two_stage and not i.acc_f64 for i in offered) == (
            terms < _F64_LIMIT
        )
        assert any(i.acc_f64 for i in offered) == (terms >= _F64_LIMIT)


def test_the_dispatcher_says_why():
    request = gc.ConvGroupedRequest(
        N=48, C=64, K=64, Hi=32, Wi=32, Y=1, X=1, arch="gfx942", direction="wgrad",
        dtype="bf16",
    )  # fmt: skip
    assert request.N * 32 * 32 == _SINGLE_LIMIT
    single = [
        s.identity
        for s in gc.registered_conv_grouped_instances("gfx942", direction="wgrad")
        if not s.identity.is_direct
        and not s.identity.two_stage
        and s.identity.dtype_a == "bf16"
    ]
    whys = [gc._admits(i, request) for i in single]
    assert whys and not any(ok for ok, _ in whys)
    assert any("long-reduction" in why for _, why in whys)
