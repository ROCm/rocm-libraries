# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ws-store two-stage wgrad (``WgradConvSpec.ws_store``, catalog ``two_stage`` 2):
K-slice ``s`` plain-stores into workspace slab ``s``, so a launch may not exceed the
slabs the binary was built with. The split-K resolvers clamp the degree, the spec
refuses a baked degree above its slabs, and the AOT adapter's plan mirrors the C++
engine's (``implicitPlan`` / ``implicitTwoStagePlan`` / ``instancePlan``): no zero fill
at exactly R slices, ``ws_store_slabs`` = the degree, and no bf16 twin on a unit-stride
problem."""

import dataclasses
from types import SimpleNamespace

import pytest

from builders.common import convolution_backward_filter as cbf
from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_implicit_gemm_wgrad import (
    WS_STORE_MAX_SPLIT,
    wgrad_ws_store_split_k,
)
from kernels.common.conv_split_k import resolve_wgrad_identity_split_k

# Long reduction into a small dW: the regime that wants a deep split.
_LONG_K = ConvProblem(N=32, Hi=512, Wi=512, C=64, K=64, Y=3, X=3, pH=1, pW=1)


def _identity(**kw):
    base = dict(
        arch="gfx950",
        dtype_d="bf16",
        tile_m=128,
        tile_n=128,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        wave_size=64,
        group_merge=1,
        ws_replicas=2,
        epilogue=None,
        split_k=2,
        two_stage=1,
        ws_store=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_the_ws_store_degree_is_capped_at_the_slabs():
    assert wgrad_ws_store_split_k(64, 4) == 4
    assert wgrad_ws_store_split_k(3, 4) == 3
    assert wgrad_ws_store_split_k(64, 32) == WS_STORE_MAX_SPLIT
    # ws_replicas 0 is the default replica count.
    assert wgrad_ws_store_split_k(64, 0) == 8


def test_the_identity_resolver_clamps_a_ws_store_instance():
    atomic_ws = resolve_wgrad_identity_split_k(_identity(), _LONG_K)
    assert atomic_ws > 2, "the long-K shape must want more than two slices"
    assert resolve_wgrad_identity_split_k(_identity(ws_store=True), _LONG_K) == 2


def test_the_spec_refuses_a_baked_degree_above_its_slabs():
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    spec = WgradConvSpec(
        problem=ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp16"),
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=64,
        vector_size_c=1,
        two_stage=True,
        ws_store=True,
        ws_replicas=4,
        split_k=4,
    )
    spec.validate()
    with pytest.raises(ValueError, match="split_k <= ws_replicas"):
        dataclasses.replace(spec, split_k=8).validate()


def _spec(dtype="bf16", ws_replicas=4):
    spec = cbf.Gfx950ConvWgradAotSpec(
        dtype=dtype,
        tile_m=128,
        tile_n=128,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        wave_size=64,
        pipeline="compv3",
        epilogue="default",
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=1,
        lds_k_outer=1,
        grouped=1,
        instance_id="0" * 40,
        split_k=2,
        two_stage=cbf.TWO_STAGE_WS_STORE,
        ws_replicas=ws_replicas,
        prefetch_global_regs=1,
    )
    return dataclasses.replace(spec, instance_id=spec.to_identity().stable_hash())


_STRIDED = cbf.Gfx950ConvWgradProblem(
    N=8, Hi=56, Wi=56, C=128, K=128, Y=3, X=3, sH=2, sW=2, pH=1, pW=1, dtype="bf16"
)


def _plan(monkeypatch, resolved, problem=_STRIDED, spec=None):
    monkeypatch.setattr(cbf, "gfx950_conv_wgrad_aot_split_k", lambda *_: resolved)
    return cbf.gfx950_conv_wgrad_aot_plan(spec or _spec(problem.dtype), problem)


def test_a_launch_at_every_slab_skips_the_zero_fill(monkeypatch):
    plan, why = _plan(monkeypatch, 4)
    assert plan is not None, why
    assert (plan.split_k, plan.ws_store_slabs, plan.zero_ws) == (4, 4, False)


def test_a_launch_below_the_slabs_zeroes_the_workspace(monkeypatch):
    plan, why = _plan(monkeypatch, 2)
    assert plan is not None, why
    assert (plan.split_k, plan.ws_store_slabs, plan.zero_ws) == (2, 2, True)


def test_a_launch_above_the_slabs_is_refused(monkeypatch):
    plan, why = _plan(monkeypatch, 8)
    assert plan is None and "ws_replicas" in why


def test_an_atomic_two_stage_plan_has_no_ws_store_slabs(monkeypatch):
    spec = dataclasses.replace(_spec(), two_stage=1)
    spec = dataclasses.replace(spec, instance_id=spec.to_identity().stable_hash())
    plan, why = _plan(monkeypatch, 4, spec=spec)
    assert plan is not None, why
    assert (plan.ws_store_slabs, plan.zero_ws) == (0, True)


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_bf16_twins_serve_strided_problems_only(monkeypatch, dtype):
    unit = dataclasses.replace(_STRIDED, sH=1, sW=1, dtype=dtype)
    plan, why = _plan(monkeypatch, 4, problem=unit)
    if dtype == "bf16":
        assert plan is None and "strided" in why
    else:
        assert plan is not None, why
