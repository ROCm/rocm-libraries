# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Distance in representable values, for the on-GPU ``use_exp2_fast`` tests.

An output of a kernel launch is float32 holding a value of the output dtype
(fp16 or bf16). ``ulp_distance`` converts both operands to that dtype and counts
the representable values between them, so "within one ULP" means the neighbouring
encoding at every magnitude, subnormals and the step across zero included. A
floor in float32 units cannot say that: it is one ULP only at one size.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np

_FORMATS = {"fp16": np.float16, "bf16": ml_dtypes.bfloat16}


def ordered_encoding(values: np.ndarray, dtype: str) -> np.ndarray:
    """The bit patterns of ``values`` in ``dtype`` as integers that grow with the
    value: consecutive representable values differ by one, and -0 and +0 are the
    same integer (0). NaN has no place in the order; the callers check finiteness
    first."""
    bits = np.asarray(values, np.float32).astype(_FORMATS[dtype]).view(np.uint16)
    bits = bits.astype(np.int32)
    magnitude = bits & 0x7FFF
    return np.where(bits & 0x8000, -magnitude, magnitude)


def ulp_distance(a: np.ndarray, b: np.ndarray, dtype: str) -> np.ndarray:
    """How many representable ``dtype`` values apart ``a`` and ``b`` are."""
    return np.abs(ordered_encoding(a, dtype) - ordered_encoding(b, dtype))
