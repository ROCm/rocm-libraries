# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The three-channel NDHWC 3x3x3 instances of the gfx942 conv AOT engines."""

from __future__ import annotations

import dataclasses

import pytest

from builders.common import convolution_few_channels_3d as few
from kernels.common import conv3d_few_channels as kernels

LABELS = [label for labels in few.LABELS.values() for label in labels]


def _ops(region):
    for op in region.ops:
        yield op
        for inner in op.regions:
            yield from _ops(inner)


def _build(label: str):
    return few.build_gfx942_conv3d_few_channels_aot(
        few.Gfx942Conv3dFewChannelsAotSpec(label)
    )


@pytest.mark.parametrize("label", LABELS)
def test_builds_under_its_own_symbol(label):
    spec = few.Gfx942Conv3dFewChannelsAotSpec(label)
    assert few.supports_gfx942_conv3d_few_channels_aot(spec) == (True, "ok")
    kernel = _build(label)
    assert kernel.name.startswith("hkp_conv3d_few_")
    names = [p.name for p in kernel.params]
    direction = spec.kernel_spec().direction
    assert names == [*kernels.POINTERS[direction], *kernels.SCALARS]


@pytest.mark.parametrize("label", LABELS)
def test_three_channel_tensor_is_accessed_by_element(label):
    """A wider access could run past the last pixel's three channels."""
    kernel = _build(label)
    seen = [
        op
        for op in _ops(kernel.body)
        if op.operands and op.operands[0].name.lstrip("%") == "Y"
    ]
    assert seen
    for op in seen:
        assert op.name in ("memref.global_load_typed", "memref.global_store_typed")
        assert op.attrs["elem_type"] in ("i16", "bf16")


def test_fold_serves_the_backward_weight_only():
    for direction, labels in few.LABELS.items():
        for label in labels:
            spec = few.Gfx942Conv3dFewChannelsAotSpec(label)
            ok, why = few.supports_gfx942_conv3d_few_channels_aot_fold(spec)
            assert ok == (direction == "wgrad"), why
            if not ok:
                with pytest.raises(ValueError, match="has no fold"):
                    few.build_gfx942_conv3d_few_channels_aot_fold(spec)
            else:
                kernel = few.build_gfx942_conv3d_few_channels_aot_fold(spec)
                assert [p.name for p in kernel.params] == ["S", "W", "wgs"]


def test_refuses_foreign_specs():
    spec = few.Gfx942Conv3dFewChannelsAotSpec(LABELS[0])
    supports = few.supports_gfx942_conv3d_few_channels_aot
    assert not supports(spec, arch="gfx950")[0]
    assert not supports(dataclasses.replace(spec, instance_id="few3d-other"))[0]
    assert not supports(dataclasses.replace(spec, dtype="fp16"))[0]
    for bad in (
        dict(channels=48),
        dict(waves=3),
        dict(lds_dwords=20000),
        dict(blocks_x=9),
        dict(xcds=0),
    ):
        cell = kernels.FewChannelsSpec("wgrad", **bad)
        assert not kernels.is_valid_few_channels_spec(cell, "gfx942")[0], bad


def test_forward_slots_never_share_a_place():
    """The lanes of one LDS read-add-write must go to different sums: a slot's columns
    share the tap along w and differ in the output row or channel."""
    order = kernels._fwd_columns()
    assert sorted(c for slot in order for c in slot if c >= 0) == list(range(81))
    for tx in range(3):
        start = tx * kernels.FWD_SLOTS
        slots = order[start : start + kernels.FWD_SLOTS]
        columns = [kernels._column(c) for slot in slots for c in slot if c >= 0]
        assert {c[2] for c in columns} == {tx}
        assert len({(tz, ty, k) for tz, ty, _, k in columns}) == 27
