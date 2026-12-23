# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for the MLA decode merge kernel (gfx942 and gfx950).

The merge kernel runs alone on synthetic route-split partials, against the numpy
merge reference (:func:`builders.mla.ref_mla_decode.ref_mla_decode_merge`):
``out`` to one bf16 ulp of the reference (plus fp32 summation noise), ``lse`` to
1e-5. The partials include what real main kernels produce for short rows: empty
splits (``part_lse = -inf`` with a NaN ``part_o`` that must never be read), a row
with one live split, and a row with no live split (``out = 0``, ``lse = -inf``).
Skips without a gfx942 / gfx950 device. Run::

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_mla_decode_merge_numeric.py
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


def _partials(B, S, H, live, seed):
    """``part_o`` / ``part_lse`` for ``live[b]`` = number of leading live splits of row b."""
    rng = np.random.default_rng(seed)
    part_o = rng.standard_normal((B * S, H, 512), dtype=np.float32)
    part_lse = (rng.standard_normal((B * S, H)) * 3.0).astype(np.float32)
    for b in range(B):
        for s in range(live[b], S):
            part_o[b * S + s] = np.nan  # an unwritten slot
            part_lse[b * S + s] = -np.inf
    return part_o, part_lse


def _check(out, lse, ref_out, ref_lse):
    assert np.array_equal(np.isneginf(lse), np.isneginf(ref_lse))
    assert np.isfinite(out).all()
    fin = np.isfinite(ref_lse)
    np.testing.assert_allclose(lse[fin], ref_lse[fin], rtol=4e-7, atol=1e-5)
    err = np.abs(out - ref_out)
    tol = 2.0**-7 * np.abs(ref_out) + 2e-6
    assert np.all(err <= tol), float(err.max())  # never more than one bf16 ulp
    # Round-to-nearest-even stays within half an ulp (2^-8 relative) except where the fp32
    # sums differ across a rounding boundary (about 1e-5 of the elements); truncation would
    # exceed it for about half of them.
    half_ulp = 2.0**-8 * np.abs(ref_out) + 2e-6
    assert np.mean(err > half_ulp) < 1e-3, float(np.mean(err > half_ulp))


@requires_gpu
@pytest.mark.parametrize("hw", [1, 2, 4, 8])
@pytest.mark.parametrize("H", [64, 128])
@pytest.mark.parametrize(
    "S,live",
    [
        (5, [5, 3, 1, 0]),  # full, short, single live split, no live split
        (1, [1, 1, 0, 1]),
        (2, [2, 1, 2, 2]),
        (64, [64, 17, 1, 63]),  # long split loop
    ],
)
def test_merge_matches_reference(H, hw, S, live):
    from builders.mla.mla_decode_runner import run_mla_decode_merge
    from builders.mla.ref_mla_decode import ref_mla_decode_merge

    B = len(live)
    part_o, part_lse = _partials(B, S, H, live, seed=S * 1000 + H)
    ref_out, ref_lse = ref_mla_decode_merge(part_o, part_lse, B, S)
    out, lse = run_mla_decode_merge(_ARCH, part_o, part_lse, B, S, slot_waves=hw)
    _check(out, lse, ref_out, ref_lse)
    if min(live) == 0:
        assert not out[live.index(0)].any()


@requires_gpu
@pytest.mark.parametrize("hw", [1, 4])
@pytest.mark.parametrize(
    "S,live",
    [(5, [5, 3, 1, 0]), (9, [9, 9, 2, 1]), (64, [64, 17, 1, 63])],
)
def test_merge_of_bf16_partials_matches_reference_on_the_rounded_partials(hw, S, live):
    """bf16 ``part_o``: the merge widens and sums in fp32, so it is exact (one bf16 ulp
    of the output) on the partials as stored, i.e. after their rounding."""
    from builders.mla.mla_decode_runner import run_mla_decode_merge
    from builders.mla.ref_mla_decode import bf16_round, ref_mla_decode_merge

    H, B = 128, len(live)
    part_o, part_lse = _partials(B, S, H, live, seed=S * 77 + H)
    part_o = bf16_round(part_o)
    ref_out, ref_lse = ref_mla_decode_merge(part_o, part_lse, B, S)
    out, lse = run_mla_decode_merge(
        _ARCH, part_o, part_lse, B, S, slot_waves=hw, partial_dtype="bf16"
    )
    _check(out, lse, ref_out, ref_lse)
    if min(live) == 0:
        assert not out[live.index(0)].any()


@requires_gpu
def test_merge_weights_by_lse():
    """Two live splits with equal ``O`` but different mass: the merge is the weighted mean."""
    from builders.mla.mla_decode_runner import run_mla_decode_merge

    H = 64
    part_o = np.zeros((2, H, 512), dtype=np.float32)
    part_o[0], part_o[1] = 1.0, 3.0
    part_lse = np.zeros((2, H), dtype=np.float32)
    part_lse[0], part_lse[1] = (
        np.log(3.0),
        0.0,
    )  # weights 3 : 1 -> (3*1 + 1*3) / 4 = 1.5
    out, lse = run_mla_decode_merge(_ARCH, part_o, part_lse, 1, 2)
    np.testing.assert_allclose(out, 1.5, rtol=2.0**-8)
    np.testing.assert_allclose(lse, np.log(4.0), atol=1e-5)


@requires_gpu
def test_merge_large_lse_values():
    """Large (but finite) LSEs must not overflow the weights: the max is subtracted."""
    from builders.mla.mla_decode_runner import run_mla_decode_merge
    from builders.mla.ref_mla_decode import ref_mla_decode_merge

    B, S, H = 2, 4, 64
    part_o, part_lse = _partials(B, S, H, [4, 4], seed=7)
    part_lse += 500.0
    ref_out, ref_lse = ref_mla_decode_merge(part_o, part_lse, B, S)
    out, lse = run_mla_decode_merge(_ARCH, part_o, part_lse, B, S)
    _check(out, lse, ref_out, ref_lse)
