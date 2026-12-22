# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Distance in representable values, for the on-GPU ``use_exp2_fast`` tests.

An output of a kernel launch is float32 holding a value of the output dtype
(fp16 or bf16). ``ulp_distance`` converts both operands to that dtype and counts
the representable values between them, so "within one ULP" means the neighbouring
encoding at every magnitude, subnormals and the step across zero included. A
floor in float32 units cannot say that: it is one ULP only at one size.

The conversion is numpy's for fp16 and ``rocke.numeric.bf16`` for bf16 (round to
nearest even, no ``ml_dtypes``), and the order of the bit patterns is
``oracle_free._analytical._ordered_array``'s, the one ordered encoding the
oracle-free contracts judge raw output bits by.
"""

from __future__ import annotations

import numpy as np
from rocke.numeric.bf16 import f32_to_bf16

from .oracle_free._analytical import _ordered_array


def raw_bits(values: np.ndarray, dtype: str) -> np.ndarray:
    """``values`` rounded to ``dtype`` (fp16 or bf16, to nearest even) as raw
    ``uint16`` bit patterns, in the shape of ``values``."""
    source = np.asarray(values, np.float32)
    if dtype == "fp16":
        bits = source.astype(np.float16).view(np.uint16)
    elif dtype == "bf16":
        bits = f32_to_bf16(source)
    else:
        raise ValueError(f"unsupported output dtype {dtype!r}")
    return bits.reshape(source.shape)


def ordered_encoding(values: np.ndarray, dtype: str) -> np.ndarray:
    """The bit patterns of ``values`` in ``dtype`` as integers that grow with the
    value: consecutive representable values differ by one, and -0 and +0 are the
    same integer. NaN has no place in the order; the callers check finiteness
    first."""
    return _ordered_array(raw_bits(values, dtype)).astype(np.int64)


def ulp_distance(a: np.ndarray, b: np.ndarray, dtype: str) -> np.ndarray:
    """How many representable ``dtype`` values apart ``a`` and ``b`` are."""
    return np.abs(ordered_encoding(a, dtype) - ordered_encoding(b, dtype))


def dropped_mass_bound(keys: int, v_max: float) -> float:
    """What the ``exp2_fast`` flush can remove from one output element: each key
    whose weight is below 2^-126 drops a term of at most ``2^-126 * max|V|``, so
    ``keys`` such keys drop ``keys * 2^-126 * max|V|``. The one place this formula
    is written."""
    return float(keys) * 2.0**-126 * float(v_max)


def within_one_ulp_or_bound(
    on: np.ndarray, off: np.ndarray, dtype: str, bound: float
) -> np.ndarray:
    """Per element: ``on`` and ``off`` are within one ULP of ``dtype``, or differ by
    at most ``bound`` (``dropped_mass_bound``), whichever is looser. The absolute
    bound decides for every element it covers, not only for outputs below 2^-126."""
    distance = ulp_distance(on, off, dtype)
    return (distance <= 1) | (
        np.abs(np.asarray(on, np.float64) - np.asarray(off, np.float64)) <= bound
    )
