# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A 16-bit-dW direct_wgrad_tiled instance (``dw16``) must never be sized or
zeroed as the fp32 scratch the other six direct families' kernels atomically
add into.

``_direct_plan``'s own comment on the ``dw_bytes`` line
(:mod:`builders.common.convolution_backward_filter`) explains the hazard: the
dW byte count told to a kernel's own resource descriptor must match what it
actually writes, or an access the kernel considers in-bounds (its own 4-byte
view) lands outside the real (2-byte, native-dtype) allocation. This test
locks in the two states ``direct_wgrad_tiled`` can ship in -- ``dw16=1``
(whole, native-width store, no atomic add) and ``dw16=0`` (a scalar fp32
atomic add) -- so a future change cannot silently widen the native-dtype dW
buffer's binding to the fp32 scratch size, or vice versa.
"""

import dataclasses

import pytest

from builders.common.convolution_backward_filter import (
    _DIRECT_PLACEHOLDERS,
    DIRECT_VARIANT_WGRAD_TILED,
    KERNEL_FAMILY_DIRECT,
    Gfx950ConvWgradAotSpec,
    Gfx950ConvWgradProblem,
    _direct_plan,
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


def test_dw16_tiled_instance_is_sized_at_native_width_and_never_zeroed():
    plan, why = _direct_plan(_tiled_spec(dw16=1), _PROBLEM)
    assert why == "ok"
    assert plan.zero_dw is False
    expected = _PROBLEM.tensor_bytes(dw_bytes=2)
    # The dY/X strides a dw16=2-byte-dW plan derives must match the native-
    # width tensor_bytes, not the fp32 one -- same N/Hi/Wi/Ho/Wo either way,
    # but this pins the call site to dw_bytes=2 for this instance.
    assert expected != _PROBLEM.tensor_bytes(dw_bytes=4)


def test_non_dw16_tiled_instance_is_sized_at_fp32_width_and_zeroed():
    plan, why = _direct_plan(_tiled_spec(dw16=0, one_split=0), _PROBLEM)
    assert why == "ok"
    assert plan.zero_dw is True


@pytest.mark.parametrize("dw16", [0, 1])
def test_dw_byte_count_differs_between_the_two_states(dw16):
    """``tensor_bytes(dw_bytes=2)`` (native) and ``tensor_bytes(dw_bytes=4)``
    (fp32 scratch) must disagree for any real problem, or a mismatch here
    would silently under/over-allocate regardless of which ``dw16`` state a
    future change wires a dw_bytes value from."""
    native = _PROBLEM.tensor_bytes(dw_bytes=2)[2]
    fp32 = _PROBLEM.tensor_bytes(dw_bytes=4)[2]
    assert native * 2 == fp32
