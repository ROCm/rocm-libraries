# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import numpy as np

from . import _hostnumerics as _native
from ._hostnumerics import *  # noqa: F403
from ._hostnumerics import __version__ as __version__


# Default NumPy containers for decoded numerical values. These are not storage
# dtypes: packed and custom encodings remain in tensor.storage and decode into
# the wider type listed here.
_DEFAULT_DECODED_DTYPES = {
    ScalarType.Boolean: np.bool_,  # noqa: F405
    ScalarType.UInt8: np.uint8,  # noqa: F405
    ScalarType.Int8: np.int8,  # noqa: F405
    ScalarType.UInt16: np.uint16,  # noqa: F405
    ScalarType.Int16: np.int16,  # noqa: F405
    ScalarType.UInt32: np.uint32,  # noqa: F405
    ScalarType.Int32: np.int32,  # noqa: F405
    ScalarType.UInt64: np.uint64,  # noqa: F405
    ScalarType.Int64: np.int64,  # noqa: F405
    ScalarType.Float16: np.float16,  # noqa: F405
    ScalarType.BFloat16: np.float32,  # noqa: F405
    ScalarType.Float32: np.float32,  # noqa: F405
    ScalarType.Float64: np.float64,  # noqa: F405
    ScalarType.ComplexFloat32: np.complex64,  # noqa: F405
    ScalarType.ComplexFloat64: np.complex128,  # noqa: F405
    ScalarType.Float8E4M3: np.float32,  # noqa: F405
    ScalarType.Float8E5M2: np.float32,  # noqa: F405
    ScalarType.Float8E4M3Fnuz: np.float32,  # noqa: F405
    ScalarType.Float8E5M2Fnuz: np.float32,  # noqa: F405
    ScalarType.Float6E2M3: np.float32,  # noqa: F405
    ScalarType.Float6E3M2: np.float32,  # noqa: F405
    ScalarType.Float4E2M1: np.float32,  # noqa: F405
    ScalarType.Int4: np.int8,  # noqa: F405
    ScalarType.E8M0: np.float32,  # noqa: F405
    ScalarType.E8M0Zero: np.float32,  # noqa: F405
    ScalarType.E5M3: np.float32,  # noqa: F405
    ScalarType.E4M3: np.float32,  # noqa: F405
}

_SCALAR_TYPES_FROM_NUMPY = {
    np.dtype(np.bool_): ScalarType.Boolean,  # noqa: F405
    np.dtype(np.uint8): ScalarType.UInt8,  # noqa: F405
    np.dtype(np.int8): ScalarType.Int8,  # noqa: F405
    np.dtype(np.uint16): ScalarType.UInt16,  # noqa: F405
    np.dtype(np.int16): ScalarType.Int16,  # noqa: F405
    np.dtype(np.uint32): ScalarType.UInt32,  # noqa: F405
    np.dtype(np.int32): ScalarType.Int32,  # noqa: F405
    np.dtype(np.uint64): ScalarType.UInt64,  # noqa: F405
    np.dtype(np.int64): ScalarType.Int64,  # noqa: F405
    np.dtype(np.float16): ScalarType.Float16,  # noqa: F405
    np.dtype(np.float32): ScalarType.Float32,  # noqa: F405
    np.dtype(np.float64): ScalarType.Float64,  # noqa: F405
    np.dtype(np.complex64): ScalarType.ComplexFloat32,  # noqa: F405
    np.dtype(np.complex128): ScalarType.ComplexFloat64,  # noqa: F405
}


def default_decoded_dtype(scalar_type) -> np.dtype:
    """Return the default NumPy dtype for decoded values of scalar_type.

    This describes the owning array returned by to_numpy, not tensor.storage's
    encoded or packed representation.
    """

    try:
        return np.dtype(_DEFAULT_DECODED_DTYPES[scalar_type])
    except KeyError as error:
        raise RuntimeError(
            f"No default decoded NumPy dtype for scalar type {scalar_type!r}"
        ) from error


def from_numpy(array: np.ndarray):
    """Create an owning tensor whose ScalarType matches the NumPy dtype exactly.

    Use from_numpy_converted to store the values in a different ScalarType.
    """

    values = np.asarray(array)
    try:
        scalar_type = _SCALAR_TYPES_FROM_NUMPY[values.dtype]
    except KeyError as error:
        raise RuntimeError(
            f"NumPy dtype {values.dtype} has no exact ScalarType; use from_numpy_converted"
        ) from error
    # Every value is representable in its matching ScalarType, so no value is rounded.
    exact = ScalarConversionOptions(  # noqa: F405
        IntegerRounding.TowardZero, IntegerOverflow.Identity  # noqa: F405
    )
    return from_numpy_converted(values, scalar_type, exact)


def from_numpy_converted(array: np.ndarray, scalar_type, options):
    """Create an owning tensor of scalar_type by converting NumPy values with options."""

    values = np.asarray(array)
    flat = values.reshape(-1)
    shape = list(values.shape)
    if np.issubdtype(values.dtype, np.complexfloating):
        return Tensor.from_complex_values(  # noqa: F405
            scalar_type, shape, [complex(value) for value in flat], options
        )
    if np.issubdtype(values.dtype, np.signedinteger):
        return Tensor.from_signed_values(  # noqa: F405
            scalar_type, shape, [int(value) for value in flat], options
        )
    if np.issubdtype(values.dtype, np.unsignedinteger) or values.dtype == np.bool_:
        return Tensor.from_unsigned_values(  # noqa: F405
            scalar_type, shape, [int(value) for value in flat], options
        )
    return Tensor.from_values(  # noqa: F405
        scalar_type, shape, [float(value) for value in flat], options
    )


def to_numpy(tensor) -> np.ndarray:
    """Decode tensor values into an owning array of default_decoded_dtype(tensor.type)."""

    return to_numpy_as(tensor, default_decoded_dtype(tensor.type))


def to_numpy_as(tensor, dtype) -> np.ndarray:
    """Decode tensor values into an owning NumPy array of dtype.

    dtype selects the decoded output container. It does not reinterpret the
    encoded bytes exposed by tensor.storage.
    """

    return np.asarray(tensor.values, dtype=dtype).reshape(tensor.shape)


def _as_default_vector_broadcast(scale, axis):
    return scale.expand_dims(axis) if len(scale.shape) == 1 else scale


def _pre_quantization_scales(scales, default_axis):
    scales = [] if scales is None else list(scales)
    return [_as_default_vector_broadcast(scale, default_axis) for scale in scales]


def _matmul_options(
    accumulator_type,
    compute_type_a,
    compute_type_b,
    math_mode,
    block_scale_a,
    block_scale_b,
    pre_quantization_scales_a,
    pre_quantization_scales_b,
    accumulation_rounding,
    conjugate_a,
    conjugate_b,
):
    options = _native._MatmulOptions(accumulator_type)
    options.accumulation_rounding = accumulation_rounding
    options.math_mode = math_mode
    options.compute_type_a = compute_type_a
    options.compute_type_b = compute_type_b
    options.pre_quantization_scales_a = _pre_quantization_scales(
        pre_quantization_scales_a, 1
    )
    options.pre_quantization_scales_b = _pre_quantization_scales(
        pre_quantization_scales_b, 0
    )
    options.block_scale_a = block_scale_a
    options.block_scale_b = block_scale_b
    options.conjugate_a = conjugate_a
    options.conjugate_b = conjugate_b
    return options


def matmul(
    a,
    b,
    output_type,
    accumulator_type,
    *,
    compute_type_a,
    compute_type_b,
    math_mode,
    block_scale_a=None,
    block_scale_b=None,
    pre_quantization_scales_a=None,
    pre_quantization_scales_b=None,
    accumulation_rounding,
    conjugate_a,
    conjugate_b,
    output_layout,
    backend,
):
    """Return the matrix product of two rank-two tensors.

    ``block_scale_a`` and ``block_scale_b`` are ``MatmulBlockScale`` values or ``None``.
    """

    options = _matmul_options(
        accumulator_type,
        compute_type_a,
        compute_type_b,
        math_mode,
        block_scale_a,
        block_scale_b,
        pre_quantization_scales_a,
        pre_quantization_scales_b,
        accumulation_rounding,
        conjugate_a,
        conjugate_b,
    )
    return _native._matmul(a, b, output_type, options, output_layout, backend)


def matmul_into(
    a,
    b,
    output,
    accumulator_type,
    *,
    compute_type_a,
    compute_type_b,
    math_mode,
    indices,
    index_order,
    backend,
    block_scale_a=None,
    block_scale_b=None,
    pre_quantization_scales_a=None,
    pre_quantization_scales_b=None,
    accumulation_rounding,
    conjugate_a,
    conjugate_b,
):
    """Write the matrix product of two rank-two tensors into output.

    ``block_scale_a`` and ``block_scale_b`` are ``MatmulBlockScale`` values or ``None``.
    """

    options = _matmul_options(
        accumulator_type,
        compute_type_a,
        compute_type_b,
        math_mode,
        block_scale_a,
        block_scale_b,
        pre_quantization_scales_a,
        pre_quantization_scales_b,
        accumulation_rounding,
        conjugate_a,
        conjugate_b,
    )
    return _native._matmul_into(a, b, output, options, indices, index_order, backend)
