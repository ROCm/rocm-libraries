# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The element-wise bounds the attention numeric tests judge a kernel by.

* :func:`attention_tolerance`: an attention output stored as fp16 or bf16,
  against the float64 oracle on the stored inputs, as an
  :class:`AttentionTolerance`.
* :data:`LSE_TOLERANCE`: a natural-log LSE side output.

Both are :class:`rocke.numeric.compare.Tolerance` bounds, checked per element.
A bound on the largest error alone would be sized by the largest outputs and
accept a zeroed or mis-scaled output wherever the output is small (a flat
softmax, a short window); an element-wise one holds every output to its own
size.

Why the output bound follows each row's size instead of a fixed absolute
part: an output row is a weighted mean of V rows, ``O[i] = sum_j p_ij V[j]``,
and its elements shrink with the number of keys the row averages (about
``1/sqrt(Sk)`` of V's size for a flat softmax over independent V draws). A
fixed absolute part sized for unit outputs gives such a row room for a
several-percent error: at ``d = 128``, ``Sk = 4096`` a bf16 output 5% too
large passed the earlier fixed ``atol = 1e-2``. The kernel's own error shrinks
with the row: rounding each probability to the operand type moves it by up to
half an ulp of itself, with a random sign, so the output error is a random sum
whose spread is about ``EPSILON / (2 * sqrt(3))`` times the root-sum-square
``sqrt(sum_j p_ij**2 V[j]**2)``, the same quantity that sets the size of the
row's outputs (their root mean square over the head dimension) for
independent V draws.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from rocke.numeric.compare import Tolerance
from rocke.numeric.tolerance import EPSILON, SUBNORMAL_STEP

__all__ = ["LSE_TOLERANCE", "OUTPUT_ATOL", "AttentionTolerance", "attention_tolerance"]

#: The output types an attention kernel stores and :func:`attention_tolerance`
#: bounds.
_OUTPUT_DTYPES = ("fp16", "bf16")

#: The row part of the bound in machine epsilons of the output type: about
#: fourteen standard deviations of the probability rounding's error (spread
#: ``EPSILON / (2 * sqrt(3))`` of the row's root mean square), so a correct
#: kernel stays well inside it over every element of a large launch, while a
#: few-percent scale error on a long reduction's small outputs does not.
_ROW_RMS_EPSILONS = 4.0

#: The keys a row may average with every probability below the output type's
#: smallest normal value: the absolute part of the bound is the square root of
#: this many subnormal steps (see :func:`attention_tolerance`).
_SUBNORMAL_ROW_KEYS = 2**16

#: The kernels keep the row maximum and sum in fp32 whatever the output type,
#: so one bound serves fp16 and bf16.
LSE_TOLERANCE = Tolerance(atol=1e-3, rtol=1e-3)

#: An absolute cap on the output error, on top of the element-wise
#: :func:`attention_tolerance` bound, which allows more near large outputs of a
#: row whose other outputs are small.
OUTPUT_ATOL = {"fp16": 2e-2, "bf16": 4e-2}


@dataclass(frozen=True, eq=False)
class AttentionTolerance(Tolerance):
    """The element-wise bound of an attention output: ``|out - ref| <= atol +
    rtol * |ref| + row_rms_rtol * rms(ref row)``.

    ``rms(ref row)`` is the root mean square of the reference over its last
    axis, the head dimension, from the finite elements of that row (a row of
    zeros, such as a keyless row, gets no room from it). The reference must
    keep that axis: a flattened output has no rows and is refused.
    """

    row_rms_rtol: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (np.isfinite(self.row_rms_rtol) and self.row_rms_rtol >= 0):
            raise ValueError(
                f"AttentionTolerance failed - row_rms_rtol={self.row_rms_rtol!r}, "
                "expected a finite value >= 0"
            )

    def bound(self, ref: npt.ArrayLike) -> np.ndarray:
        """``atol + rtol * |ref| + row_rms_rtol * rms(ref row)``: the largest
        error each element may have."""
        ref = np.asarray(ref, dtype=np.float64)
        if ref.ndim < 2:
            raise ValueError(
                f"AttentionTolerance.bound failed - ref.shape={ref.shape}, expected "
                "the head dimension as the last of at least two axes"
            )
        finite = np.where(np.isfinite(ref), ref, 0.0)
        row_rms = np.sqrt(np.mean(finite * finite, axis=-1, keepdims=True))
        return super().bound(ref) + self.row_rms_rtol * row_rms


def attention_tolerance(dtype: str) -> AttentionTolerance:
    """The element-wise bound of an attention output stored as ``dtype`` (fp16
    or bf16), against the float64 oracle.

    * ``rtol = EPSILON[dtype]``: rounding the output on store moves it by up to
      half an ulp of itself, and a row dominated by one key carries that key's
      probability rounding (up to half an ulp) on the same scale.
    * ``row_rms_rtol``: the probability rounding of a row that averages many
      keys, which scales with the row's root mean square (module docstring).
    * ``atol = sqrt(2**16)`` subnormal steps of ``dtype``: a probability below
      the type's smallest normal value is rounded to a fixed step (the type's
      subnormal step, relative to the row's largest weight), so a row whose
      keys all sit far below its largest weight, as under a dominant sink,
      keeps an absolute error that does not shrink with its outputs: about
      that step times the square root of the row's key count, for values of
      unit size. The same step bounds an output stored below the smallest
      normal value. It is ``2**-16`` for fp16 and negligible for bf16, whose
      normal range is fp32's.

    The parts that follow the output are relative, so V of any size is covered
    with no scale argument."""
    if dtype not in _OUTPUT_DTYPES:
        raise ValueError(
            f"attention_tolerance failed - dtype={dtype!r}, expected one of "
            f"{_OUTPUT_DTYPES}"
        )
    epsilon = EPSILON[dtype]
    return AttentionTolerance(
        atol=SUBNORMAL_STEP[dtype] * math.sqrt(_SUBNORMAL_ROW_KEYS),
        rtol=epsilon,
        row_rms_rtol=_ROW_RMS_EPSILONS * epsilon,
    )
