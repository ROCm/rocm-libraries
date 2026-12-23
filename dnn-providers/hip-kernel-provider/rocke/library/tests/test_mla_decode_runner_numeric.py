# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU end-to-end lane of the MLA decode family (gfx942 and gfx950).

Runs the planned launch (main kernel + merge) through the torch-free host runner
and checks ``(out, lse)`` against the fp32 numpy whole-op reference with the gate
bars: ``max|out - ref| / peak(|ref|) <= 1e-2`` and ``|lse - ref| <= 1e-3``. Covers
the plan's own split rule, forced split counts (``S = 1`` direct, ``S`` larger than
the tile count so splits are empty), ragged lengths with ``len 0`` / ``len 1`` /
tile-edge rows, and a padded KV row stride. Skips without a gfx942 / gfx950 device.
"""

from __future__ import annotations

import numpy as np
import pytest
from rocke.tests.gpu import probe_device_arch

_ARCH = probe_device_arch()[0]
requires_gpu = pytest.mark.skipif(
    _ARCH not in ("gfx942", "gfx950"), reason="needs a gfx942 or gfx950 GPU"
)
pytestmark = pytest.mark.gpu

# Gate bars (the output and LSE tolerances every decode launch must meet) and the tighter bars tied
# to the measured error (out max-abs-err / peak about 3e-3, lse error about 1e-6): a regression that
# doubles the error fails the tight bar long before it reaches the gate.
GATE_OUT_TOL = 1e-2
GATE_LSE_TOL = 1e-3
# Both arches store bf16 partials by default: the partial adds up to one bf16 rounding (2^-9 = 2e-3)
# of each split's normalised O on top of the ~3e-3 (4.3e-3 for rows of a few hundred tokens) the f32
# partials give. Measured: 6.0e-3 on gfx950, 5.26e-3 on gfx942 (H=128, B=32, rows of ~260 tokens).
OUT_TOL = 7e-3
LSE_TOL = 1e-4


def _run_and_check(
    lens, H, *, num_splits=None, row_stride=576, seed=0, ref_scale=1.0, **plan_kw
):
    from builders.mla.mla_decode_runner import run_mla_decode
    from builders.mla.ref_mla_decode import make_decode_problem, ref_mla_decode

    p = make_decode_problem(lens, H, seed=seed, row_stride=row_stride)
    ref_out, ref_lse = ref_mla_decode(
        p["q"], p["kv"], p["kv_indptr"], p["kv_indices"], p["sm_scale"] * ref_scale
    )
    res = run_mla_decode(
        _ARCH,
        p["q"],
        p["kv"],
        p["kv_indptr"],
        p["kv_indices"],
        p["sm_scale"],
        num_splits=num_splits,
        **plan_kw,
    )
    assert np.isfinite(res.out).all(), "unwritten (NaN) output"
    empty = np.array([n == 0 for n in lens])
    assert np.array_equal(np.isneginf(res.lse), np.isneginf(ref_lse))
    assert not res.out[empty].any()
    peak = max(float(np.abs(ref_out).max()), 1e-6)
    err = float(np.abs(res.out - ref_out).max()) / peak
    assert err <= GATE_OUT_TOL, f"gate: out err/peak {err:.3e}"
    assert err <= OUT_TOL, f"out err/peak {err:.3e}"
    fin = np.isfinite(ref_lse)
    lerr = float(np.abs(res.lse[fin] - ref_lse[fin]).max()) if fin.any() else 0.0
    assert lerr <= GATE_LSE_TOL, f"gate: lse err {lerr:.3e}"
    assert lerr <= LSE_TOL, f"lse err {lerr:.3e}"
    return res


@requires_gpu
@pytest.mark.parametrize("H", [64, 128])
@pytest.mark.parametrize("lens", [[512], [300, 1, 2049, 33], [0, 17, 1024, 0, 5]])
def test_planned_launch(H, lens):
    res = _run_and_check(lens, H, seed=H)
    assert res.plan.num_splits >= 1


@requires_gpu
@pytest.mark.parametrize("H", [64, 128])
@pytest.mark.parametrize("S", [1, 2, 5, 64])
def test_forced_split_counts(H, S):
    lens = [1, 31, 32, 33, 700, 0, 4096]
    res = _run_and_check(lens, H, num_splits=S, seed=S)
    assert res.plan.merge == (S > 1)


@requires_gpu
def test_many_rows_more_than_cus():
    """B above the CU count: the plan does not split, every workgroup is direct."""
    lens = [(7 * i) % 97 + 1 for i in range(400)]
    res = _run_and_check(lens, 64, seed=3)
    assert res.plan.num_splits == 1 and not res.plan.merge


@requires_gpu
def test_padded_kv_row_stride():
    """Pool rows padded past 576 columns: the pad (1e4) must never be read."""
    _run_and_check([200, 40], 64, row_stride=640, seed=11, num_splits=3)


@requires_gpu
def test_h128_layout_follows_the_plan_through_the_runner():
    """The plan-built launch for H=128: two 16-head groups for few rows, and on gfx942 the
    32-heads-per-wave layout for many rows; both run end to end against the fp32 reference.
    """
    small = _run_and_check([900, 300], 128, seed=21)
    assert small.plan.spec.head_groups() == 2 and small.plan.spec.heads_per_wave == 16
    large = _run_and_check([257 + (i % 7) for i in range(32)], 128, seed=22)
    if _ARCH == "gfx942":
        assert (large.plan.spec.heads_per_wave, large.plan.spec.head_groups()) == (
            32,
            1,
        )


@requires_gpu
@pytest.mark.parametrize("H", [64, 128])
@pytest.mark.parametrize(
    "lens", [[32768] * 8, [32768, 9000, 32768, 17, 32768, 20000, 5, 32768]]
)
def test_the_shipped_long_context_plan_runs_end_to_end(H, lens):
    """Few rows of very long context: the launch the plan ships for them (on gfx942 the large-pool
    layout with non-temporal KV loads, and the route the plan picks) against the fp32 reference. The
    plan's own spec is the one that runs: nothing is forced."""
    res = _run_and_check(lens, H, seed=H + len(lens))
    assert res.plan.spec.partial_dtype == ("bf16" if res.plan.merge else "f32")
    if _ARCH == "gfx942" and len(set(lens)) == 1:
        assert (
            res.plan.spec.kv_nt
        )  # the pool of these rows is past the non-temporal threshold


@requires_gpu
@pytest.mark.parametrize("H,num_splits", [(64, None), (128, None), (64, 9), (128, 17)])
def test_repeated_launches_are_bitwise_identical(H, num_splits):
    """Race / stale-state guard: the same plan-built launch five times, each into freshly allocated,
    poisoned device buffers (new addresses, other LDS and register history between launches),
    must return identical bits: an un-synchronised DMA or id-ring read shows up as a difference
    or a wrong value."""
    from builders.mla.mla_decode_runner import run_mla_decode
    from builders.mla.ref_mla_decode import make_decode_problem

    p = make_decode_problem([2049, 33, 700, 1, 513], H, seed=H)
    outs = [
        run_mla_decode(
            _ARCH,
            p["q"],
            p["kv"],
            p["kv_indptr"],
            p["kv_indices"],
            p["sm_scale"],
            num_splits=num_splits,
        )
        for _ in range(5)
    ]
    for r in outs[1:]:
        assert np.array_equal(r.out.view(np.uint32), outs[0].out.view(np.uint32))
        assert np.array_equal(r.lse.view(np.uint32), outs[0].lse.view(np.uint32))


@requires_gpu
@pytest.mark.parametrize("ref_scale", [1.5, 0.5])
def test_check_catches_a_planted_scale_bug(ref_scale):
    """Negative control: the launch is right, the reference uses the wrong softmax scale
    (what a kernel that folded the scale wrongly would produce): the checks must FAIL.
    """
    with pytest.raises(AssertionError):
        _run_and_check([700, 300], 64, seed=5, ref_scale=ref_scale)
    _run_and_check([700, 300], 64, seed=5)  # and the unplanted run passes
