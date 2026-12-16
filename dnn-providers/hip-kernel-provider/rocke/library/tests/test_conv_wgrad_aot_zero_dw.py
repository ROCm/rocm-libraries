# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A single-stage implicit-GEMM wgrad instance baked with the atomic epilogue
(catalog ``split_k > 1``) accumulates into dW, so its plan zeroes dW even when
the resolver launches it at degree 1."""

from builders.common import convolution_backward_filter as cbf


def _spec(split_k):
    return cbf.Gfx950ConvWgradAotSpec(
        dtype="bf16",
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
        epilogue="cshuffle",
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=2,
        lds_k_outer=1,
        grouped=1,
        instance_id="zero-dw-test",
        split_k=split_k,
        prefetch_global_regs=1,
    )


def _plan(monkeypatch, spec, resolved):
    monkeypatch.setattr(cbf, "gfx950_conv_wgrad_aot_split_k", lambda *_: resolved)
    problem = cbf.Gfx950ConvWgradProblem(
        N=8, Hi=28, Wi=28, C=128, K=128, Y=3, X=3, pH=1, pW=1, dtype="bf16"
    )
    return cbf._implicit_plan(spec, problem, allow_16bit_atomic_split_k=True)


def test_atomic_epilogue_zeroes_dw_when_resolved_to_one(monkeypatch):
    plan, why = _plan(monkeypatch, _spec(2), 1)
    assert plan is not None, why
    assert plan.split_k == 1
    assert plan.zero_dw


def test_plain_store_instance_resolved_to_one_does_not_zero(monkeypatch):
    plan, why = _plan(monkeypatch, _spec(1), 1)
    assert plan is not None, why
    assert not plan.zero_dw


def test_split_launch_zeroes_dw(monkeypatch):
    plan, why = _plan(monkeypatch, _spec(2), 2)
    assert plan is not None, why
    assert plan.zero_dw
