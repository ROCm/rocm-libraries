# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``_patch_view`` of the gfx950 wgrad AOT adapter: a non-overlapping patch problem
(filter == stride, no padding, no dilation, ungrouped) read as the same bytes in a
stride-1 problem with one dY row per image."""

import dataclasses

import pytest

from builders.common import convolution_backward_filter as cbf

_PATCH = cbf.Gfx950ConvWgradProblem(
    N=2, Hi=16, Wi=24, C=3, K=64, Y=4, X=8, sH=4, sW=8, dtype="bf16"
)


def test_a_patch_problem_is_viewed_as_one_dy_row_per_image():
    view = cbf._patch_view(_PATCH)
    assert view is not None
    # N * Ho images of Y rows and Wo columns, X * C channels per pixel.
    assert (view.N, view.Hi, view.Wi, view.C) == (2 * 4, 4, 3, 8 * 3)
    assert (view.Y, view.X, view.sH, view.sW) == (4, 1, 1, 1)
    # The same dY and dW bytes: K channels, N * Ho * Wo reduction rows.
    assert view.K == _PATCH.K
    assert view.N * view.Ho * view.Wo == _PATCH.N * _PATCH.Ho * _PATCH.Wo
    assert view.Y * view.X * view.C == _PATCH.Y * _PATCH.X * _PATCH.C


@pytest.mark.parametrize(
    "over",
    [
        dict(groups=3),
        dict(X=1, sW=1),  # no column patch: nothing to fold into channels
        dict(sH=2),  # filter != stride
        dict(pH=1),
        dict(pW=1),
        dict(dH=2),
        dict(dW=2),
        dict(Hi=17),  # Hi not a multiple of Y
        dict(Wi=25),  # Wi not a multiple of X
    ],
)
def test_an_overlapping_or_ragged_problem_has_no_patch_view(over):
    assert cbf._patch_view(dataclasses.replace(_PATCH, **over)) is None
