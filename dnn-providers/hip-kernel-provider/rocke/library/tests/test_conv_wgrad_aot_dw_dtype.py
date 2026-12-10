# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""direct_wgrad_tiled ships only in its dw16 mode: the kernel stores dW whole at
its native 16-bit width, which is how the engine allocates dW.

A dw16=0 kernel adds a scalar fp32 into dW through FLAT global atomics, 4
bytes per element. FLAT accesses carry no buffer resource and so no
NumRecords range clamp, so no byte count told at launch can keep such a write
inside the native-width allocation: the packaged contract refuses the
instance outright (``_direct_error`` and ``_direct_plan`` in
:mod:`builders.common.convolution_backward_filter`), and the shipped catalog
holds none.
"""

import dataclasses
import json

import pytest

from builders.common.convolution_backward_filter import (
    _DIRECT_PLACEHOLDERS,
    BUFFER_DW,
    DIRECT_VARIANT_WGRAD_TILED,
    KERNEL_FAMILY_DIRECT,
    Gfx950ConvWgradAotSpec,
    Gfx950ConvWgradProblem,
    _direct_plan,
    gfx950_conv_wgrad_aot_plan,
    supports_gfx950_conv_wgrad_aot,
)

_PROBLEM = Gfx950ConvWgradProblem(N=2, Hi=8, Wi=8, C=16, K=16, Y=1, X=1, dtype="bf16")


def _tiled_spec(dw16: int, one_split: int = 1) -> Gfx950ConvWgradAotSpec:
    fields = dict(
        dtype="bf16",
        wave_size=64,
        grouped=0,
        instance_id="0" * 40,
        kernel_family=KERNEL_FAMILY_DIRECT,
        direct_variant=DIRECT_VARIANT_WGRAD_TILED,
        filter_h=1,
        filter_w=1,
        stride_h=1,
        stride_w=1,
        pad_h=0,
        pad_w=0,
        dilation_h=1,
        dilation_w=1,
        cpg=0,
        kpg=0,
        prefetch=2,
        row_unroll=0,
        rows_per_seg=0,
        target_blocks=256,
        unfold_n=1,
        wave_c16=1,
        wave_k16=1,
        waves_c=2,
        waves_k=2,
        pingpong=0,
        pp_tight=0,
        q_groups=0,
        row_tail=0,
        gpack=0,
        one_split=one_split,
        dw16=dw16,
    )
    fields.update(_DIRECT_PLACEHOLDERS)
    return Gfx950ConvWgradAotSpec(**fields)


def test_dw16_tiled_instance_is_served_unzeroed():
    plan, why = _direct_plan(_tiled_spec(dw16=1), _PROBLEM)
    assert why == "ok"
    assert plan.zero_dw is False
    assert plan.buffer_bytes(BUFFER_DW) == _PROBLEM.tensor_bytes(dw_bytes=2)[2]


# dW is 9.4e8 elements: 1.89e9 bytes at its native width, 3.77e9 at fp32.
_WIDE_DW_PROBLEM = Gfx950ConvWgradProblem(
    N=1, Hi=8, Wi=8, C=6144, K=6144, Y=5, X=5, dtype="bf16"
)


def test_the_problem_gate_bounds_dw_at_fp32_width_before_any_plan():
    """The graph contract (``_problem_error``, as the C++ ``deriveGeometry``)
    bounds dW at the widest element a packaged family could bake, so the
    native-width sizing of ``_direct_plan`` is defence in depth below it, never
    the gate a problem meets first: this problem is refused for the dw16
    instance too."""
    spec = dataclasses.replace(_tiled_spec(dw16=1), filter_h=5, filter_w=5)
    plan, why = gfx950_conv_wgrad_aot_plan(spec, _WIDE_DW_PROBLEM)
    assert plan is None
    assert "dW byte count" in why


@pytest.mark.parametrize(("dw16", "one_split"), [(0, 0), (0, 1), (1, 0)])
def test_any_other_tiled_mode_is_refused(dw16, one_split):
    spec = _tiled_spec(dw16=dw16, one_split=one_split)
    ok, why = supports_gfx950_conv_wgrad_aot(spec)
    assert not ok
    assert "dw16=1, one_split=1" in why
    if not dw16:
        plan, why = _direct_plan(spec, _PROBLEM)
        assert plan is None
        assert "adds fp32 into dW" in why


@pytest.mark.parametrize("value", [2, -1])
def test_a_flag_knob_outside_zero_one_is_refused(value):
    """A flag knob is 0 or 1, never coerced: the C++ parser refuses anything
    else too."""
    for field in ("dw16", "pingpong"):
        spec = dataclasses.replace(_tiled_spec(dw16=1), **{field: value})
        ok, why = supports_gfx950_conv_wgrad_aot(spec)
        assert not ok
        assert field in why


def test_the_shipped_catalog_has_no_tiled_instance_but_dw16():
    from dispatch import grouped_convolution as gc

    tiled = [
        s.identity
        for s in gc.registered_conv_grouped_instances("gfx950", direction="wgrad")
        if s.identity.algorithm == DIRECT_VARIANT_WGRAD_TILED
    ]
    assert tiled
    for identity in tiled:
        knobs = json.loads(identity.knobs)
        assert knobs.get("dw16") is True and knobs.get("one_split") is True, identity
