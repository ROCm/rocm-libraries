# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Torch-free fp64 numpy references for spatial batch normalisation.

Layout is chosen by ``channel_axis``: ``1`` for NCHW / NCDHW (``x`` shaped
``(N, C, ...)``), ``-1`` for channels-last (``x`` shaped ``(N, ..., C)``).  Inputs
are widened to fp64 so the reference carries no rounding of its own; the kernels
under test round to the storage dtype.

Conventions match the kernels:

* ``Y`` and the saved inverse standard deviation use the biased variance;
* the running variance is updated with the unbiased variance ``M / max(M - 1, 1)
  * var`` (``M`` samples per channel), the running mean with the batch mean;
* a backward pass without BOTH saved statistics recomputes them from ``x``
  (biased variance, ``1 / sqrt(var + eps)``);
* inference normalises with the supplied statistics: ``stat_form="var_eps"`` takes
  the variance and computes ``1 / sqrt(var + eps)`` (no ``fabs``), ``"inv_var"``
  takes the inverse standard deviation directly.

Gamma, beta and all statistics are f32 values in the kernels' contract; callers
pass them already rounded to f32 (``round_to_dtype(a, "f32")``).  The running
statistics are returned separately from the inputs, so an aliased in / out
buffer pair is checked against the same expected values.
"""

from __future__ import annotations

__all__ = [
    "batchnorm_forward_reference",
    "batchnorm_backward_reference",
    "batchnorm_batch_statistics",
    "round_to_dtype",
]


def _bshape(x, channel_axis):
    shape = [1] * x.ndim
    shape[channel_axis] = x.shape[channel_axis]
    return tuple(shape)


def _reduce_axes(x, channel_axis):
    axis = channel_axis % x.ndim
    return tuple(a for a in range(x.ndim) if a != axis)


def round_to_dtype(a, dtype):
    """Round fp64 values to ``dtype`` ("f16", "bf16", "f32") and widen back to fp64."""
    import numpy as np

    from .bf16 import bf16_to_f32, f32_to_bf16

    d = {"fp16": "f16", "fp32": "f32"}.get(dtype, dtype)
    a = np.asarray(a, dtype=np.float64)
    if d == "f16":
        return a.astype(np.float16).astype(np.float64)
    if d == "f32":
        return a.astype(np.float32).astype(np.float64)
    if d == "bf16":
        return bf16_to_f32(f32_to_bf16(a.astype(np.float32))).astype(np.float64)
    raise ValueError(f"unsupported dtype {dtype!r}")


def batchnorm_forward_reference(
    x,
    gamma,
    beta,
    running_mean,
    running_var,
    *,
    training,
    eps=1e-5,
    momentum=0.1,
    channel_axis=1,
    stat_form="var_eps",
    out_dtype=None,
):
    """Forward batch norm.  Returns a dict with ``y``, ``mean``, ``invstd``,
    ``running_mean`` and ``running_var`` (all fp64).  ``out_dtype`` (``"f16"``,
    ``"bf16"``, ``"f32"``) rounds ``y`` to the stored dtype of the ``Y`` stream (a
    mixed form stores f32 ``Y`` for an f16 / bf16 ``x``); ``None`` leaves it exact.  ``mean`` / ``invstd`` are
    the batch statistics in training and the supplied statistics in inference
    (``running_var`` is the inverse standard deviation when
    ``stat_form="inv_var"``; training always uses ``"var_eps"``)."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    rm = np.asarray(running_mean, dtype=np.float64)
    rv = np.asarray(running_var, dtype=np.float64)
    shape = _bshape(x, channel_axis)
    axes = _reduce_axes(x, channel_axis)
    if training:
        m = x.size // x.shape[channel_axis]
        mean = x.mean(axis=axes)
        var = ((x - mean.reshape(shape)) ** 2).mean(axis=axes)
        unbias = m / max(m - 1, 1)
        new_rm = (1.0 - momentum) * rm + momentum * mean
        new_rv = (1.0 - momentum) * rv + momentum * var * unbias
    else:
        mean, var = rm, rv
        new_rm, new_rv = rm.copy(), rv.copy()
    if not training and stat_form == "inv_var":
        invstd = var
    else:
        invstd = 1.0 / np.sqrt(var + eps)
    y = (x - mean.reshape(shape)) * (invstd * gamma).reshape(shape) + beta.reshape(
        shape
    )
    if out_dtype is not None:
        y = round_to_dtype(y, out_dtype)
    return {
        "y": y,
        "mean": mean,
        "invstd": invstd,
        "running_mean": new_rm,
        "running_var": new_rv,
    }


def batchnorm_batch_statistics(x, *, eps=1e-5, channel_axis=1):
    """Batch mean and inverse standard deviation ``1 / sqrt(var + eps)`` of ``x``
    per channel (biased variance), the statistics a backward pass recomputes when
    the saved ones are not supplied.  Returns ``(mean, invstd)`` (fp64)."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    shape = _bshape(x, channel_axis)
    axes = _reduce_axes(x, channel_axis)
    mean = x.mean(axis=axes)
    var = ((x - mean.reshape(shape)) ** 2).mean(axis=axes)
    return mean, 1.0 / np.sqrt(var + eps)


def batchnorm_backward_reference(
    x,
    dy,
    scale,
    mean=None,
    invstd=None,
    *,
    eps=1e-5,
    channel_axis=1,
    dy_dtype=None,
    dx_dtype=None,
):
    """Backward batch norm.  Returns ``dx``, ``dscale``, ``dbias`` plus the
    ``mean`` / ``invstd`` used (fp64).

    The saved statistics are used only when BOTH ``mean`` and ``invstd`` are
    given; if either is ``None`` both are recomputed from ``x`` with ``eps``
    (:func:`batchnorm_batch_statistics`).  ``dy_dtype`` / ``dx_dtype`` name the
    stored dtypes of the ``dY`` input and ``dX`` output streams (a mixed backward
    loads f32 ``dY`` for an f16 / bf16 ``x``; ``dX`` keeps the ``x`` dtype): ``dy`` is
    rounded to ``dy_dtype`` on entry and ``dx`` to ``dx_dtype`` on exit, ``None``
    leaves them exact."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    if dy_dtype is not None:
        dy = round_to_dtype(dy, dy_dtype)
    scale = np.asarray(scale, dtype=np.float64)
    if mean is None or invstd is None:
        mean, invstd = batchnorm_batch_statistics(x, eps=eps, channel_axis=channel_axis)
    mean = np.asarray(mean, dtype=np.float64)
    invstd = np.asarray(invstd, dtype=np.float64)
    shape = _bshape(x, channel_axis)
    axes = _reduce_axes(x, channel_axis)
    m = x.size // x.shape[channel_axis]
    xhat = (x - mean.reshape(shape)) * invstd.reshape(shape)
    dbias = dy.sum(axis=axes)
    dscale = (dy * xhat).sum(axis=axes)
    dx = (scale * invstd / m).reshape(shape) * (
        m * dy - dbias.reshape(shape) - xhat * dscale.reshape(shape)
    )
    if dx_dtype is not None:
        dx = round_to_dtype(dx, dx_dtype)
    return {
        "dx": dx,
        "dscale": dscale,
        "dbias": dbias,
        "mean": mean,
        "invstd": invstd,
    }
