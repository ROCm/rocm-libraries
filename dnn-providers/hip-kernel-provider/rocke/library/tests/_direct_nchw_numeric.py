# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host side of the native-NCHW direct-convolution GPU tests, without torch.

The native-NCHW families read and write channels-first tensors (``X``
NCHW, ``Y`` NKHW, weights KCYX before the plan-time repack). The references
are :mod:`rocke.numeric.conv`'s float64 channels-last ones, fed transposed
views of the decoded stored values and transposed back, so the kernels are
checked in their own layouts with no torch and no device-side transpose.
This is the one home of the native-NCHW numpy references: :func:`conv_fwd`,
:func:`conv_dgrad` and :func:`conv_wgrad` take the geometry as arguments
(stride, padding and dilation per axis or one int for both, and groups), and
the ``nchw_*_reference`` functions take it from a problem
(:func:`problem_geometry`).

:func:`assert_sum_of_products_close` bounds every output element on its own
(:func:`rocke.numeric.tolerance.sum_of_products_tolerance` of the reference on
the operands' absolute values), so a small element the kernel lost or zeroed
cannot pass under a peak-relative bound.

:func:`stored_uniform` draws operands (from :mod:`_direct_conv_numeric`);
:func:`peak_error` is the tests' metric, ``max|out - ref| / max(max|ref|, 1)``
on the decoded output, infinite when the output holds a non-finite value (an
element the kernel did not write stays poisoned).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from rocke.numeric import conv, storage
from rocke.numeric.compare import assert_within_tolerance, peak_relative_error
from rocke.numeric.tolerance import sum_of_products_tolerance

from ._direct_conv_numeric import poisoned, stored_uniform

__all__ = [
    "assert_sum_of_products_close",
    "conv_dgrad",
    "conv_fwd",
    "conv_wgrad",
    "nchw_dgrad_reference",
    "nchw_fwd_reference",
    "nchw_wgrad_reference",
    "peak_error",
    "poisoned",
    "problem_geometry",
    "stored_uniform",
]


def _nhwc(a: npt.ArrayLike) -> np.ndarray:
    return np.asarray(a).transpose(0, 2, 3, 1)


def _nchw(a: np.ndarray) -> np.ndarray:
    return a.transpose(0, 3, 1, 2)


def problem_geometry(p, stride=None) -> dict:
    """The ``stride`` / ``pad`` / ``dilation`` / ``groups`` arguments of the
    references for problem ``p`` (per-axis padding and dilation; ``stride``
    overrides the problem's one stride, e.g. with a per-axis pair)."""
    return dict(
        stride=p.stride if stride is None else stride,
        pad=(p.PAD, p.PAD_W),
        dilation=(p.dil_h, p.dil_w),
        groups=p.groups,
    )


def conv_fwd(x, w, stride=1, pad=0, dilation=1, groups=1) -> np.ndarray:
    """``y[N, K, Ho, Wo]`` of ``x[N, C, H, W]`` and ``w[K, C / groups, KH, KW]``
    (cross-correlation, float64)."""
    return _nchw(
        conv.conv_fwd(
            _nhwc(x),
            _nhwc(w),
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=groups,
        )
    )


def conv_dgrad(dy, w, x_shape, stride=1, pad=0, dilation=1, groups=1) -> np.ndarray:
    """``dx`` (shape ``x_shape``, NCHW) of ``dy[N, K, Ho, Wo]`` and
    ``w[K, C / groups, KH, KW]``."""
    return _nchw(
        conv.conv_dgrad(
            _nhwc(dy),
            _nhwc(w),
            in_spatial=tuple(x_shape[2:]),
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=groups,
        )
    )


def conv_wgrad(x, dy, w_shape, stride=1, pad=0, dilation=1, groups=1) -> np.ndarray:
    """``dw`` (shape ``w_shape``, KCYX) of ``x[N, C, H, W]`` and
    ``dy[N, K, Ho, Wo]``."""
    return _nchw(
        conv.conv_wgrad(
            _nhwc(x),
            _nhwc(dy),
            filter_spatial=tuple(w_shape[2:]),
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=groups,
        )
    )


def nchw_fwd_reference(p, x: npt.ArrayLike, w: npt.ArrayLike) -> np.ndarray:
    """``y[N, K, Ho, Wo]`` of ``x[N, C, H, W]`` and ``w[K, C / groups, KH, KW]``."""
    return conv_fwd(x, w, **problem_geometry(p))


def nchw_dgrad_reference(p, dy: npt.ArrayLike, w: npt.ArrayLike) -> np.ndarray:
    """``dx[N, C, H, W]`` of ``dy[N, K, Ho, Wo]`` and ``w[K, C / groups, KH, KW]``."""
    dy = np.asarray(dy)
    return conv_dgrad(dy, w, (dy.shape[0], p.total_c, p.H, p.W), **problem_geometry(p))


def nchw_wgrad_reference(p, x: npt.ArrayLike, dy: npt.ArrayLike) -> np.ndarray:
    """``dw[K, C / groups, KH, KW]`` of ``x[N, C, H, W]`` and ``dy[N, K, Ho, Wo]``."""
    return conv_wgrad(x, dy, (p.total_k, p.cpg, p.KH, p.KW), **problem_geometry(p))


def assert_sum_of_products_close(
    out,
    ref,
    magnitude,
    dtype: str,
    products: int,
    restored: bool = False,
    context: str = "",
) -> None:
    """Every element of the decoded ``dtype`` output ``out`` within the
    :func:`~rocke.numeric.tolerance.sum_of_products_tolerance` of ``ref``.

    ``magnitude`` is the reference on the operands' absolute values (the same
    reference function on ``abs`` of each operand). A kernel that sums at most
    ``products`` products in fp32 and stores once rounds a partial sum at most
    once per addition (twice that covers an accumulator that truncates).
    ``restored``: the ``w_tail`` binaries store the output, re-read it in
    ``dtype`` and add the restored element's products, so one partial sum is
    rounded to ``dtype``; that bound (with one more such rounding of slack,
    far above the fp32 sum's for these filters and channel counts) is used
    instead."""
    if restored:
        tol = sum_of_products_tolerance(
            dtype, magnitude, partial_dtype=dtype, partial_roundings=3
        )
    else:
        tol = sum_of_products_tolerance(
            dtype, magnitude, partial_roundings=max(2, 2 * int(products))
        )
    assert_within_tolerance(out, ref, tol, context=context)


def peak_error(out: np.ndarray, ref: np.ndarray, dtype: str) -> float:
    """``max|out - ref| / max(max|ref|, 1)`` of the stored ``dtype`` output
    ``out``; ``inf`` when ``out`` holds a non-finite value."""
    values = storage.decode(out, dtype).astype(np.float64)
    if not np.isfinite(values).all():
        return float("inf")
    return peak_relative_error(values, ref, floor=1.0)
