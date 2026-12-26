# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU tests of the torch-free NCHW references in ``_direct_nchw_numeric.py``
(a hand-computed case, a naive loop oracle, and the adjoint identities
``<fwd(X, W), dY> == <X, dgrad(dY, W)> == <W, wgrad(X, dY)>`` in fp64) and of
the data helpers in ``_nchw_conv_ref.py``."""

from __future__ import annotations

import numpy as np
import pytest

from tests._direct_nchw_numeric import (
    assert_sum_of_products_close,
    conv_dgrad,
    conv_fwd,
    conv_wgrad,
)
from tests._nchw_conv_ref import (
    device_array,
    from_device,
    nan_fill,
    out_hw,
    rel_err,
    seeded_uniform,
    tensor_like,
)

# (N, C, K, H, W, KH, KW, stride, pad, dilation, groups)
_CASES = [
    (2, 3, 4, 9, 11, 3, 3, 1, 1, 1, 1),
    (1, 4, 6, 12, 10, 3, 3, 2, 0, 1, 1),
    (2, 3, 5, 13, 17, 5, 3, (2, 1), (2, 1), 1, 1),
    (1, 2, 3, 14, 15, 3, 3, 1, 4, 4, 1),
    (2, 4, 4, 8, 20, 1, 7, (1, 2), (0, 9), (1, 3), 1),
    (1, 6, 9, 10, 10, 3, 3, 1, (1, 2), 1, 3),
    (2, 8, 8, 11, 13, 3, 5, 2, (1, 2), (1, 2), 8),  # depthwise
    (1, 3, 4, 16, 16, 4, 4, 4, 0, 1, 1),  # patch
    (1, 5, 5, 1, 40, 1, 16, (1, 8), (0, 4), 1, 1),
]


def _naive(X, W, stride, pad, dilation, groups):
    n, c, h, w = X.shape
    k, cpg, kh, kw = W.shape
    sh, sw = (stride, stride) if np.isscalar(stride) else stride
    ph, pw = (pad, pad) if np.isscalar(pad) else pad
    dh, dw = (dilation, dilation) if np.isscalar(dilation) else dilation
    ho, wo = out_hw(h, w, stride, pad, dilation, kh, kw)
    kpg = k // groups
    y = np.zeros((n, k, ho, wo))
    for b in range(n):
        for ko in range(k):
            g = ko // kpg
            for i in range(ho):
                for j in range(wo):
                    acc = 0.0
                    for ci in range(cpg):
                        for r in range(kh):
                            for s in range(kw):
                                hi, wi = i * sh - ph + r * dh, j * sw - pw + s * dw
                                if 0 <= hi < h and 0 <= wi < w:
                                    acc += X[b, g * cpg + ci, hi, wi] * W[ko, ci, r, s]
                    y[b, ko, i, j] = acc
    return y


def _case_data(case):
    n, c, k, h, w, kh, kw, s, p, d, g = case
    X = seeded_uniform((n, c, h, w), 1).astype(np.float64)
    Wt = seeded_uniform((k, c // g, kh, kw), 2).astype(np.float64)
    ho, wo = out_hw(h, w, s, p, d, kh, kw)
    dY = seeded_uniform((n, k, ho, wo), 3).astype(np.float64)
    return X, Wt, dY, dict(stride=s, pad=p, dilation=d, groups=g)


def test_hand_computed_case():
    X = np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3)
    Wt = np.array([[[[1, 0], [0, -1]]]], np.float32)
    # Y[i, j] = X[i, j] - X[i + 1, j + 1]
    assert conv_fwd(X, Wt).tolist() == [[[[-4.0, -4.0], [-4.0, -4.0]]]]
    dY = np.ones((1, 1, 2, 2), np.float32)
    assert conv_dgrad(dY, Wt, X.shape).tolist() == [
        [[[1.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.0, -1.0, -1.0]]]
    ]
    # dW[r, s] = sum of the window of X at tap (r, s)
    assert conv_wgrad(X, dY, Wt.shape).tolist() == [[[[12.0, 16.0], [24.0, 28.0]]]]
    # padding 1 grows the output to 4 x 4 and the corner sees only X[0, 0].
    y = conv_fwd(X, Wt, pad=1)
    assert y.shape == (1, 1, 4, 4) and y[0, 0, 0, 0] == -1.0 and y[0, 0, 3, 3] == 9.0


@pytest.mark.parametrize("case", _CASES)
def test_fwd_matches_the_naive_loop(case):
    X, Wt, _, kw = _case_data(case)
    np.testing.assert_allclose(conv_fwd(X, Wt, **kw), _naive(X, Wt, **kw), atol=1e-12)


@pytest.mark.parametrize("case", _CASES)
def test_dgrad_and_wgrad_are_adjoints_of_fwd(case):
    X, Wt, dY, kw = _case_data(case)
    y = conv_fwd(X, Wt, **kw)
    assert y.shape == dY.shape
    lhs = float((y * dY).sum())
    dX = conv_dgrad(dY, Wt, X.shape, **kw)
    dW = conv_wgrad(X, dY, Wt.shape, **kw)
    assert dX.shape == X.shape and dW.shape == Wt.shape
    assert float((X * dX).sum()) == pytest.approx(lhs, rel=1e-12)
    assert float((Wt * dW).sum()) == pytest.approx(lhs, rel=1e-12)


def test_the_per_element_bound_catches_a_lost_small_element():
    """A zeroed small output passes a peak-relative bound but not the
    per-element one."""
    X, Wt, _, kw = _case_data(_CASES[0])
    ref = conv_fwd(X, Wt, **kw)
    mag = conv_fwd(np.abs(X), np.abs(Wt), **kw)
    out = ref.astype(np.float16).astype(np.float64)
    assert_sum_of_products_close(out, ref, mag, "fp16", 3 * 3 * 3)
    small = np.unravel_index(int(np.argmin(np.abs(ref))), ref.shape)
    big = np.unravel_index(int(np.argmax(np.abs(ref))), ref.shape)
    out[small] = 0.0 if ref[small] else 1e-3
    assert rel_err(out, ref) < 1e-2
    with pytest.raises(AssertionError, match="1 of"):
        assert_sum_of_products_close(out, ref, mag, "fp16", 3 * 3 * 3)
    out[small] = ref[small]
    out[big] *= 1.01
    with pytest.raises(AssertionError):
        assert_sum_of_products_close(out, ref, mag, "fp16", 3 * 3 * 3)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_device_dtypes_round_trip(dtype):
    x = seeded_uniform((4, 5), 7)
    dev, q = device_array(x, dtype)
    assert dev.dtype == (np.uint16 if dtype == "bf16" else np.float16)
    assert np.array_equal(from_device(dev, dtype), q)
    assert np.abs(q - x).max() < (8e-3 if dtype == "bf16" else 1e-3)
    nan = nan_fill((2, 3), dtype)
    assert nan.dtype == dev.dtype and np.isnan(from_device(nan, dtype)).all()


def test_rel_err_flags_non_finite_output():
    ref = np.full(4, 2.0)
    assert rel_err(ref, ref) == 0.0
    assert rel_err(np.array([2.0, np.nan, 2.0, 2.0]), ref) == float("inf")
    assert rel_err(ref + 0.5, ref) == pytest.approx(0.25)


def test_seeded_uniform_is_reproducible():
    a, b = seeded_uniform((3, 4), 5), seeded_uniform((3, 4), 5)
    assert a.dtype == np.float32 and np.array_equal(a, b)
    assert not np.array_equal(a, seeded_uniform((3, 4), 6))
    assert -1.0 <= a.min() and a.max() < 1.0


def test_tensor_like_has_the_repack_api():
    a = tensor_like(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    assert a.permute(2, 0, 1).shape == (4, 2, 3)
    assert a.permute(2, 0, 1).contiguous().flags["C_CONTIGUOUS"]
    z = a.new_zeros(2, 3, 5)
    z[..., :4] = a
    assert z.shape == (2, 3, 5) and z[..., 4].sum() == 0 and z.dtype == a.dtype
