# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host side of the native-NCHW direct-convolution GPU tests, without torch.

The native-NCHW families read and write channels-first tensors (``X``
NCHW, ``Y`` NKHW, weights KCYX before the plan-time repack). The references
are :mod:`rocke.numeric.conv`'s float64 channels-last ones, fed transposed
views of the decoded stored values and transposed back, so the kernels are
checked in their own layouts with no torch and no device-side transpose.

:func:`stored_uniform` draws operands (from :mod:`_direct_conv_numeric`);
:func:`peak_error` is the tests' metric, ``max|out - ref| / max(max|ref|, 1)``
on the decoded output, infinite when the output holds a non-finite value (an
element the kernel did not write stays poisoned).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from rocke.numeric import conv, storage
from rocke.numeric.compare import peak_relative_error

from ._direct_conv_numeric import poisoned, stored_uniform

__all__ = [
    "nchw_dgrad_reference",
    "nchw_fwd_reference",
    "nchw_wgrad_reference",
    "peak_error",
    "poisoned",
    "stored_uniform",
]


def _nhwc(a: npt.ArrayLike) -> np.ndarray:
    return np.asarray(a).transpose(0, 2, 3, 1)


def _nchw(a: np.ndarray) -> np.ndarray:
    return a.transpose(0, 3, 1, 2)


def _geometry(p) -> dict:
    """Stride, per-axis padding, dilation and groups of problem ``p``."""
    return dict(
        stride=p.stride,
        padding=(p.PAD, p.PAD_W),
        dilation=(p.dil_h, p.dil_w),
        groups=p.groups,
    )


def nchw_fwd_reference(p, x: npt.ArrayLike, w: npt.ArrayLike) -> np.ndarray:
    """``y[N, K, Ho, Wo]`` of ``x[N, C, H, W]`` and ``w[K, C / groups, KH, KW]``."""
    return _nchw(conv.conv_fwd(_nhwc(x), _nhwc(w), **_geometry(p)))


def nchw_dgrad_reference(p, dy: npt.ArrayLike, w: npt.ArrayLike) -> np.ndarray:
    """``dx[N, C, H, W]`` of ``dy[N, K, Ho, Wo]`` and ``w[K, C / groups, KH, KW]``."""
    return _nchw(
        conv.conv_dgrad(_nhwc(dy), _nhwc(w), in_spatial=(p.H, p.W), **_geometry(p))
    )


def nchw_wgrad_reference(p, x: npt.ArrayLike, dy: npt.ArrayLike) -> np.ndarray:
    """``dw[K, C / groups, KH, KW]`` of ``x[N, C, H, W]`` and ``dy[N, K, Ho, Wo]``."""
    return _nchw(
        conv.conv_wgrad(
            _nhwc(x), _nhwc(dy), filter_spatial=(p.KH, p.KW), **_geometry(p)
        )
    )


def peak_error(out: np.ndarray, ref: np.ndarray, dtype: str) -> float:
    """``max|out - ref| / max(max|ref|, 1)`` of the stored ``dtype`` output
    ``out``; ``inf`` when ``out`` holds a non-finite value."""
    values = storage.decode(out, dtype).astype(np.float64)
    if not np.isfinite(values).all():
        return float("inf")
    return peak_relative_error(values, ref, floor=1.0)
