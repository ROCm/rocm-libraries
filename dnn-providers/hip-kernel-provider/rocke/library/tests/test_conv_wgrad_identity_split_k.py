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


def test_split_capable_instances_split_the_long_reduction():
    """On the long-K shape both reductions actually split: the packed atomic
    within gfx950's 16-bit cap, the workspace at 2 or more."""
    from kernels.common.conv_split_k import WGRAD_ATOMIC_16BIT_MAX_SPLIT_K

    atomic = resolve_wgrad_identity_split_k(
        _identity(split_k=2, epilogue="cshuffle"), _LONG_K
    )
    assert 1 < atomic <= WGRAD_ATOMIC_16BIT_MAX_SPLIT_K
    two_stage = resolve_wgrad_identity_split_k(
        _identity(split_k=2, two_stage=1, ws_replicas=4), _LONG_K
    )
    assert two_stage >= 2


_GATE_SHAPES = (
    _LONG_K,
    ConvProblem(N=1, Hi=7, Wi=7, C=512, K=512, Y=3, X=3, pH=1, pW=1),
    ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=1, X=1),
    ConvProblem(N=4, Hi=28, Wi=28, C=96, K=96, Y=3, X=3, pH=1, pW=1, groups=96),
    ConvProblem(N=2, Hi=14, Wi=14, C=256, K=128, Y=3, X=3, pH=1, pW=1, groups=4),
    ConvProblem(N=64, Hi=7, Wi=7, C=2048, K=512, Y=1, X=1),
)


def test_the_real_resolver_gives_each_fixed_reduction_a_degree_of_one_or_more():
    """The gate the monkeypatched tests below guard, on the real resolver:
    with the reduction fixed, ``resolve_conv_split_k`` returns a degree of at
    least 1 on that reduction (``two_stage`` set exactly for the workspace),
    over shapes of each regime."""
    from kernels.common.conv_split_k import resolve_conv_split_k

    for shape in _GATE_SHAPES:
        for reduction, epilogue, allow_unsplit in (
            ("atomic", "cshuffle", True),
            ("workspace", None, False),
        ):
            r = resolve_conv_split_k(
                "wgrad",
                shape,
                arch="gfx950",
                dtype="fp16",
                tile_m=128,
                tile_n=128,
                tile_k=32,
                block_size=256,
                group_merge=1,
                ws_replicas=4,
                reduction=reduction,
                epilogue=epilogue,
                allow_unsplit=allow_unsplit,
            )
            assert r.split_k >= 1, (shape, reduction, r)
            if r.split_k > 1:
                assert r.two_stage == (reduction == "workspace"), (shape, r)


def test_split_capable_degree_is_not_the_catalog_placeholder_by_construction():
    # The resolver is a pure function of the problem: the catalog's baked 2 and
    # an arbitrary other split-capable value resolve identically.
    assert resolve_wgrad_identity_split_k(
        _identity(split_k=2), _LONG_K
    ) == resolve_wgrad_identity_split_k(_identity(split_k=8), _LONG_K)


def _resolver_returning(degree):
    return lambda *a, **k: SimpleNamespace(split_k=degree, two_stage=False, reason="x")


def test_nonpositive_resolver_result_is_rejected_not_clamped(monkeypatch):
    """Defence in depth, not a reachable input: the real resolver never
    returns a degree below 1 (pinned above), so the resolver is replaced by
    one that does, to show the result is refused rather than clamped."""
    import pytest

    import kernels.common.conv_split_k as mod

    monkeypatch.setattr(mod, "resolve_conv_split_k", _resolver_returning(0))
    for ident in (
        _identity(split_k=2),
        _identity(split_k=2, two_stage=1, ws_replicas=4),
    ):
        with pytest.raises(ValueError, match="nonpositive"):
            resolve_wgrad_identity_split_k(ident, _LONG_K)


def test_stage2_reduce_identity_is_keyed_by_replicas_and_dtype():
    """One Stage 2 identity (``DIRECT_WGRAD_REDUCE``): a different replica count
    or fold dtype must resolve to a different binary, never alias Stage 1's."""
    from kernels.conv.direct_aot_jobs import wgrad_reduce_identity
    from kernels.conv.direct_variants import DIRECT_WGRAD_REDUCE

    r8 = wgrad_reduce_identity("gfx950", 64, 8, "bf16", dtype_d="bf16")
    assert r8.algorithm == DIRECT_WGRAD_REDUCE
    assert r8 != wgrad_reduce_identity("gfx950", 64, 4, "bf16", dtype_d="bf16")
    assert r8 != wgrad_reduce_identity("gfx950", 64, 8, "fp16", dtype_d="fp16")


# The shape the cap's evidence was gathered on (n128c24H192W192_k24R3S3_p1q1).
# The sweep passes it at degree 128; an earlier report of a failure at 128 was
# not reproduced, so the cap of 64 is a precautionary margin, not a boundary.
_CITED = ConvProblem(N=128, Hi=192, Wi=192, C=24, K=24, Y=3, X=3, pH=1, pW=1)


def test_resolved_degrees_of_representative_shapes():
    """The cap property, not the cost model's exact picks: the golden vectors
    pin those, in the provider's C++
    ``TestGfx950ConvWgradGeometry.FullPlansMatchTheAdapter`` (every shipped
    instance's degree on each golden problem, from
    ``make_conv_wgrad_aot_test_vectors.py``) -- loosen a degree assertion here
    only while that test keeps the exact pick. The single-stage packed atomic
    is held to at most gfx950's
    WGRAD_ATOMIC_16BIT_MAX_SPLIT_K and reaches it on the cited shape; the
    two-stage workspace splits (degree >= 2) and may go past the cap."""
    from kernels.common.conv_split_k import WGRAD_ATOMIC_16BIT_MAX_SPLIT_K

    atomic = _identity(split_k=2, epilogue="cshuffle")
    two_stage = _identity(split_k=2, two_stage=1, ws_replicas=4)
    assert resolve_wgrad_identity_split_k(atomic, _CITED) == (
        WGRAD_ATOMIC_16BIT_MAX_SPLIT_K
    )
    assert resolve_wgrad_identity_split_k(two_stage, _CITED) > (
        WGRAD_ATOMIC_16BIT_MAX_SPLIT_K
    )
    for shape in (_CITED, _LONG_K):
        assert (
            1
            <= resolve_wgrad_identity_split_k(atomic, shape)
            <= (WGRAD_ATOMIC_16BIT_MAX_SPLIT_K)
        )
        assert resolve_wgrad_identity_split_k(two_stage, shape) >= 2


def test_two_stage_instance_that_cannot_split_is_refused():
    """One K tile (N*Ho*Wo = 1): Stage 1 has nothing to split."""
    import pytest

    tiny = ConvProblem(N=1, Hi=1, Wi=1, C=64, K=64, Y=1, X=1, groups=64)
    with pytest.raises(ValueError, match="no room to split"):
        resolve_wgrad_identity_split_k(
            _identity(split_k=2, two_stage=1, ws_replicas=4), tiny
        )


def test_two_stage_workspace_over_the_i32_limit_is_refused():
    import pytest

    big = ConvProblem(N=1, Hi=7, Wi=7, C=4096, K=4096, Y=3, X=3, pH=1, pW=1)
    with pytest.raises(ValueError, match="ws_bytes"):
        resolve_wgrad_identity_split_k(
            _identity(split_k=2, two_stage=1, ws_replicas=16), big
        )


def test_a_resolution_on_the_other_reduction_is_refused(monkeypatch):
    """The resolver's reduction must be the binary's: a two-stage instance's
    workspace split, a single-stage instance's packed atomic. Defence in
    depth, not a reachable input: the real resolver honours a fixed
    reduction (pinned above), so it is replaced by one that does not."""
    import pytest

    import kernels.common.conv_split_k as mod

    monkeypatch.setattr(
        mod,
        "resolve_conv_split_k",
        lambda *a, **k: SimpleNamespace(split_k=4, two_stage=False, reason="x"),
    )
    with pytest.raises(ValueError, match="no workspace split"):
        resolve_wgrad_identity_split_k(
            _identity(split_k=2, two_stage=1, ws_replicas=4), _LONG_K
        )
    monkeypatch.setattr(
        mod,
        "resolve_conv_split_k",
        lambda *a, **k: SimpleNamespace(split_k=4, two_stage=True, reason="x"),
    )
    with pytest.raises(ValueError, match="workspace reduction"):
        resolve_wgrad_identity_split_k(_identity(split_k=2), _LONG_K)


def test_helper_identities_take_the_flavor_of_the_pipeline_launching_them():
    """A helper is built alongside the instance that launches it: its identity
    (its cache key) names that flavor, not the module default."""
    from kernels.conv.direct_aot_jobs import (
        DirectCaps,
        _helper_identity,
        _split_reduce_identity,
        wgrad_reduce_identity,
        wgrad_slab_fold_identity,
    )
    from kernels.conv.direct_variants import DIRECT_WGRAD_FOLD

    reduce_default = wgrad_reduce_identity("gfx950", 64, 8, "bf16", dtype_d="bf16")
    for flavor in ("llvm22", "llvm24"):
        reduce = wgrad_reduce_identity(
            "gfx950", 64, 8, "bf16", dtype_d="bf16", llvm_flavor=flavor
        )
        assert reduce.llvm_flavor == flavor
        assert reduce.knobs == reduce_default.knobs
        fold = _helper_identity(
            "gfx950",
            64,
            DIRECT_WGRAD_FOLD,
            DirectCaps(KH=3, PAD=1, stride=1, cpg=1, kpg=1),
            {"taps": 9, "out": "bf16"},
            "bf16",
            llvm_flavor=flavor,
        )
        assert fold.llvm_flavor == flavor
        slab = wgrad_slab_fold_identity(
            "gfx950", 64, "bf16", 8, "bf16", llvm_flavor=flavor
        )
        assert slab.llvm_flavor == flavor
        assert (
            slab.knobs
            == wgrad_slab_fold_identity("gfx950", 64, "bf16", 8, "bf16").knobs
        )
        split = _split_reduce_identity("gfx950", 64, 2, "bf16", llvm_flavor=flavor)
        assert split.llvm_flavor == flavor
