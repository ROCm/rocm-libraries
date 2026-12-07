# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The implicit-GEMM wgrad accumulation floor (TF32 on gfx950).

CPU-only. An implicit-GEMM wgrad CTA sums its whole K slice into one fp32
accumulator per dW element; past :data:`WGRAD_MAX_SLICE_K` that chain misses
the TF32 verify bound. Pins the floor itself, the resolver holding auto and
override degrees at or above it, the planner's ``min_split_k``, the offer
predicate refusing unsplit binaries, and the benchmark's degree filter.
"""

from __future__ import annotations

import pytest
from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_implicit_gemm_wgrad import (
    WGRAD_MAX_SLICE_K,
    _wg_K,
    wgrad_accuracy_min_split_k,
)
from kernels.common.conv_split_k import resolve_conv_split_k
from kernels.conv.kernel_identity import KernelIdentity, identity_supports_problem
from kernels.conv.split_k_planner import (
    SplitKKernel,
    SplitKProblem,
    SplitKReduction,
    select_split_k_plan,
    split_k_cost_model,
)

LIMIT = WGRAD_MAX_SLICE_K[("gfx950", "tf32")]


def _p3d(n, d, c, k, f):
    pad = f // 2
    return ConvProblem(
        N=n, Hi=d, Wi=d, C=c, K=k, Y=f, X=f, pH=pad, pW=pad,
        Di=d, Z=f, sD=1, pD=pad, dD=1,
    )  # fmt: skip


# The corpus problems whose unsplit TF32 kernels failed verify (wg_K 4.1M-8.2M),
# one at the limit's neighbourhood (2.1M) and one under it (0.9M).
LONG = _p3d(2, 160, 1, 32, 3)  # wg_K = 8192000
POINTWISE_LONG = _p3d(2, 160, 32, 3, 1)  # wg_K = 8192000
MID = _p3d(1, 128, 1, 32, 3)  # wg_K = 2097152
SHORT = _p3d(1, 96, 1, 32, 3)  # wg_K = 884736

TILES = ((32, 32, 32, 256), (16, 64, 64, 256), (16, 32, 32, 128), (64, 64, 16, 256))


def test_floor_values():
    assert LIMIT == 1 << 20
    assert wgrad_accuracy_min_split_k(LIMIT, "gfx950", "tf32") == 1
    assert wgrad_accuracy_min_split_k(LIMIT + 1, "gfx950", "tf32") == 2
    assert wgrad_accuracy_min_split_k(_wg_K(LONG), "gfx950", "tf32") == 8
    assert wgrad_accuracy_min_split_k(_wg_K(MID), "gfx950", "tf32") == 2
    assert wgrad_accuracy_min_split_k(_wg_K(SHORT), "gfx950", "tf32") == 1
    # fp32 math, native TF32 (gfx942) and 16-bit types carry no floor.
    for arch, dt in (("gfx950", "fp32"), ("gfx942", "tf32"), ("gfx950", "bf16")):
        assert wgrad_accuracy_min_split_k(_wg_K(LONG), arch, dt) == 1


def _resolve(problem, tile, **kw):
    tm, tn, tk, bs = tile
    return resolve_conv_split_k(
        "wgrad",
        problem,
        arch="gfx950",
        dtype="fp32",
        tile_m=tm,
        tile_n=tn,
        tile_k=tk,
        block_size=bs,
        **kw,
    )


@pytest.mark.parametrize("problem", [LONG, POINTWISE_LONG, MID, SHORT])
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("reduction", ["auto", "atomic", "workspace"])
def test_auto_degree_respects_floor(problem, tile, reduction):
    floor = wgrad_accuracy_min_split_k(_wg_K(problem), "gfx950", "tf32")
    kw = {"reduction": reduction, "allow_unsplit": reduction != "workspace"}
    r = _resolve(problem, tile, compute_dtype="tf32", **kw)
    assert r.split_k >= floor
    # Without a compute dtype, or for fp32 math, the answer is unchanged.
    assert _resolve(problem, tile, compute_dtype="fp32", **kw) == _resolve(
        problem, tile, **kw
    )
    # Where the unconstrained pick already clears the floor, it stands. The
    # comparison is with a kernel on the same cost constants (native fp32 MFMA
    # inputs have their own), and no accuracy floor.
    free = _resolve(problem, tile, compute_dtype="bf16", **kw)
    if free.split_k >= floor:
        assert (r.split_k, r.two_stage) == (free.split_k, free.two_stage)


def test_override_is_held_to_floor_explicit_is_not():
    tile = TILES[0]
    r = _resolve(LONG, tile, compute_dtype="tf32", override=1)
    assert r.split_k == 8 and "accuracy floor 8" in r.reason
    assert _resolve(LONG, tile, compute_dtype="tf32", override=16).split_k == 16
    assert _resolve(LONG, tile, override=1).split_k == 1
    # An explicit degree is the caller's own.
    assert _resolve(LONG, tile, compute_dtype="tf32", split_k=1).split_k == 1
    assert _resolve(SHORT, tile, compute_dtype="tf32", override=1).split_k == 1


def test_planner_min_split_k():
    cost = split_k_cost_model("gfx950")
    problem = SplitKProblem(m=32, n=27, k=_wg_K(LONG), batch=1, operand_bytes=4)
    kernel = SplitKKernel(32, 32, 32, 4)
    red = (SplitKReduction("atomic", "fp32"),)
    for floor in (1, 3, 8, 500):
        plan = select_split_k_plan(
            problem, kernel, red, cost, allow_unsplit=floor == 1, min_split_k=floor
        )
        assert plan.split_k >= floor
        assert all(s >= floor for s, _, _ in plan.candidates if s > 1)
    with pytest.raises(ValueError):
        select_split_k_plan(
            problem, kernel, red, cost, allow_unsplit=False, min_split_k=1 << 30
        )


_UNSPLIT = (
    "wgrad-implicit_gemm-tf32.tf32.fp32-3d-t32x32x32-w2x2-a16x16x32-v4x1x1-"
    "compv3-default-grp-kouter-pfa-wave64-gfx950-llvm23"
)
_SPLIT = _UNSPLIT.replace("-kouter-pfa", "-kouter-sk2-pfa")
_TWO_STAGE = _UNSPLIT.replace("-kouter-pfa", "-kouter-sk2-2stage-wsr8-pfa")
_FP32 = _UNSPLIT.replace("tf32.tf32.fp32", "fp32").replace("a16x16x32", "a16x16x4")


def _supports(label, problem):
    return identity_supports_problem(
        KernelIdentity.from_label(label), problem, llvm_flavor="llvm23"
    )


def test_offer_refuses_unsplit_tf32_past_the_limit():
    ok, why = _supports(_UNSPLIT, LONG)
    assert not ok and "split_k >= 8" in why, why
    ok, why = _supports(_UNSPLIT, MID)
    assert not ok and "split_k >= 2" in why, why
    assert _supports(_UNSPLIT, SHORT)[0]
    # Split-K binaries launch at a degree; fp32 math has no floor.
    for label in (_SPLIT, _TWO_STAGE, _FP32):
        assert _supports(label, LONG)[0], label


def test_benchmark_degrees_respect_floor():
    pytest.importorskip("torch")
    from benchmarks.common.benchmark_implicit_gemm_conv import _runtime_split_ks

    fp32_split = _FP32.replace("-kouter-pfa", "-kouter-sk2-pfa")
    for label, floor in ((_SPLIT, 8), (_TWO_STAGE, 8), (fp32_split, 1)):
        ident = KernelIdentity.from_label(label)
        degrees = _runtime_split_ks(LONG, ident, 0, (1, 2, 4, 8, 16, 1024))
        assert degrees and min(degrees) >= max(2, floor), (label, degrees)
