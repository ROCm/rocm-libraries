# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The engine allocates dW at its native 16-bit width, so direct_wgrad_tiled
writes it only in its dw16 mode, which stores dW whole at that width.

Any other mode writes a scalar fp32 per element through FLAT global stores or
atomics, 4 bytes. FLAT accesses carry no buffer resource and so no NumRecords
range clamp (CDNA4 ISA Sec. 10.2, no V#, and Sec. 10.4, global addressing;
the MUBUF range check of Sec. 9.1.5.1, which clamps the implicit-GEMM edge
tiles, does not apply), so no
byte count told at launch could keep such a write inside
the native-width allocation: the plan (``_direct_plan`` in
:mod:`builders.common.convolution_backward_filter`) binds the kernel to a
zeroed fp32 workspace of dW's element count instead, and casts it into dW with
the reduce helper at one replica.
"""

import dataclasses
import json

import pytest

from builders.common.convolution_backward_filter import (
    _DIRECT_PLACEHOLDERS,
    ABI_WGRAD_REDUCE,
    BUFFER_DW,
    BUFFER_WS,
    DIRECT_VARIANT_WGRAD_TILED,
    HELPER_VARIANT_WGRAD_REDUCE,
    KERNEL_FAMILY_DIRECT,
    KERNEL_SELF,
    TILED_CAST_WS_REPLICAS,
    Gfx950ConvWgradAotSpec,
    Gfx950ConvWgradProblem,
    _direct_plan,
    gfx950_conv_wgrad_aot_plan,
    gfx950_conv_wgrad_aot_reduce_fields,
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
    spec = Gfx950ConvWgradAotSpec(**fields)
    return dataclasses.replace(spec, instance_id=spec.to_identity().stable_hash())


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


@pytest.mark.parametrize("one_split", [0, 1])
def test_an_fp32_tiled_instance_writes_a_workspace_the_reduce_helper_casts(one_split):
    spec = _tiled_spec(dw16=0, one_split=one_split)
    ok, why = supports_gfx950_conv_wgrad_aot(spec)
    assert ok, why
    plan, why = _direct_plan(spec, _PROBLEM)
    assert why == "ok"
    conv, cast = plan.steps
    assert (conv.kernel, conv.buffers) == (
        KERNEL_SELF,
        ("dy", "x", BUFFER_WS, None),
    )
    assert (cast.kernel, cast.abi, cast.buffers) == (
        HELPER_VARIANT_WGRAD_REDUCE,
        ABI_WGRAD_REDUCE,
        (BUFFER_WS, None, BUFFER_DW, None),
    )
    # The workspace holds dW's elements at fp32 and is zeroed (the kernel adds
    # into it unless one_split); dW is written whole by the cast.
    assert plan.buffer_bytes(BUFFER_WS) == _PROBLEM.tensor_bytes(dw_bytes=4)[2]
    assert dict(cast.values)["ws_bytes"] == plan.buffer_bytes(BUFFER_WS)
    assert dict(cast.values)["dw_bytes"] == _PROBLEM.tensor_bytes(dw_bytes=2)[2]
    assert (plan.zero_ws, plan.zero_dw) == (True, False)
    fields = gfx950_conv_wgrad_aot_reduce_fields(spec)
    assert fields["reduce_ws_replicas"] == TILED_CAST_WS_REPLICAS == 1


def test_dw16_without_one_split_is_refused():
    """Defence in depth: no shipped instance and no spec rocKE builds has dw16
    without one_split (rocKE's own gate refuses it, pinned below), so this
    hand-built spec is not a reachable input. It checks that the adapter's
    gate refuses it too, should a malformed KDP ever carry one."""
    ok, why = supports_gfx950_conv_wgrad_aot(_tiled_spec(dw16=1, one_split=0))
    assert not ok
    assert "needs one_split" in why


def test_rocke_never_builds_a_dw16_tiled_spec_without_one_split():
    """The upstream gate that keeps dw16-without-one_split specs out of the
    catalog: rocKE's ``is_valid_wgrad_tiled_spec`` refuses them, and the
    shipped catalog holds none (see
    test_the_shipped_catalog_has_tiled_instances_of_both_dw_widths)."""
    from kernels.common.conv_direct_grouped import DirectConvProblem
    from kernels.common.conv_direct_wgrad_tiled import (
        DirectWgradTiledSpec,
        is_valid_wgrad_tiled_spec,
    )

    problem = DirectConvProblem(
        N=2, H=8, W=8, groups=1, cpg=16, kpg=16, KH=1, KW=1, PAD=0, dtype="bf16"
    )
    ok, why = is_valid_wgrad_tiled_spec(
        DirectWgradTiledSpec(problem=problem, dw16=True, one_split=False)
    )
    assert not ok
    assert "needs one_split" in why


def test_a_dw16_tiled_instance_needs_no_reduce_helper():
    with pytest.raises(ValueError):
        gfx950_conv_wgrad_aot_reduce_fields(_tiled_spec(dw16=1))


@pytest.mark.parametrize("value", [2, -1])
def test_a_flag_knob_outside_zero_one_is_refused(value):
    """A flag knob is 0 or 1, never coerced: the C++ parser refuses anything
    else too. Defence in depth: the catalog and the enumerate tool only ever
    write 0 or 1 (rocKE's knobs are booleans), so this guards a malformed KDP,
    not a reachable input."""
    for field in ("dw16", "pingpong"):
        spec = dataclasses.replace(_tiled_spec(dw16=1), **{field: value})
        ok, why = supports_gfx950_conv_wgrad_aot(spec)
        assert not ok
        assert field in why


def test_the_shipped_catalog_has_tiled_instances_of_both_dw_widths():
    from dispatch import grouped_convolution as gc

    tiled = [
        json.loads(s.identity.knobs)
        for s in gc.registered_conv_grouped_instances("gfx950", direction="wgrad")
        if s.identity.algorithm == DIRECT_VARIANT_WGRAD_TILED
    ]
    assert any(knobs.get("dw16") for knobs in tiled)
    assert any(not knobs.get("dw16") for knobs in tiled)
    for knobs in tiled:
        assert not knobs.get("dw16") or knobs.get("one_split") is True, knobs
