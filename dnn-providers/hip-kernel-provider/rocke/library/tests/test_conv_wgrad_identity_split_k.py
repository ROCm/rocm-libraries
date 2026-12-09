# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``resolve_wgrad_identity_split_k``: the one split-K degree every reader of an
AOT-cached implicit-GEMM wgrad instance launches at.

An instance baked without a split-K epilogue (``split_k == 1``) is held at
degree 1 with no resolver call; a split-capable one resolves from the problem's
real shape and never replays the catalog's 1-or-2 placeholder."""

from types import SimpleNamespace

from kernels.common.conv_split_k import resolve_wgrad_identity_split_k
from kernels.common._conv_implicit_gemm_common import ConvProblem


def _identity(**kw):
    base = dict(
        arch="gfx950",
        dtype_d="fp16",
        tile_m=128,
        tile_n=128,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        wave_size=64,
        group_merge=1,
        ws_replicas=0,
        epilogue=None,
        split_k=1,
        two_stage=0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


# Long reduction into a small dW: the regime that wants a split.
_LONG_K = ConvProblem(N=32, Hi=512, Wi=512, C=64, K=64, Y=3, X=3, pH=1, pW=1)


def test_unsplit_instance_is_held_at_degree_one():
    assert resolve_wgrad_identity_split_k(_identity(split_k=1), _LONG_K) == 1


def test_split_capable_instance_resolves_a_positive_degree():
    degree = resolve_wgrad_identity_split_k(_identity(split_k=2), _LONG_K)
    assert degree >= 1


def test_two_stage_instance_resolves_a_positive_degree():
    degree = resolve_wgrad_identity_split_k(
        _identity(split_k=2, two_stage=1, ws_replicas=4), _LONG_K
    )
    assert degree >= 1


def test_split_capable_degree_is_not_the_catalog_placeholder_by_construction():
    # The resolver is a pure function of the problem: the catalog's baked 2 and
    # an arbitrary other split-capable value resolve identically.
    assert resolve_wgrad_identity_split_k(
        _identity(split_k=2), _LONG_K
    ) == resolve_wgrad_identity_split_k(_identity(split_k=8), _LONG_K)
