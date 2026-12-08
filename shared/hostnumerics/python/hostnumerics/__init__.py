# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING as _TYPE_CHECKING

from ._hostnumerics import (
    E8M0Underflow,
    FloatingOverflow,
    FloatingRounding,
    FloatingSourcePrecision,
    IntegerOverflow,
    IntegerRounding,
    IndexRange,
    prime_index_range,
    Layout,
    Permutation,
    ScalarCategory,
    ScalarType,
    ScalarTypeInfo,
    Shape,
    ScalarConversionOptions,
    Tensor,
    scalar_type_info,
)
from ._hostnumerics import __version__ as __version__

__all__ = [
    "__version__",
    "ScalarCategory",
    "ScalarType",
    "ScalarTypeInfo",
    "scalar_type_info",
    "Permutation",
    "Shape",
    "IndexRange",
    "prime_index_range",
    "Layout",
    "IntegerRounding",
    "IntegerOverflow",
    "FloatingRounding",
    "FloatingSourcePrecision",
    "FloatingOverflow",
    "E8M0Underflow",
    "ScalarConversionOptions",
    "Tensor",
    "default_decoded_dtype",
    "from_numpy",
    "from_numpy_converted",
    "to_numpy",
    "to_numpy_as",
]

if _TYPE_CHECKING:
    import numpy as np


# Default NumPy containers for decoded numerical values. These are not storage
# dtypes: packed and custom encodings remain in tensor.storage and decode into
# the wider type listed here.
_DEFAULT_DECODED_DTYPES = {
    ScalarType.Boolean: "bool",
    ScalarType.UInt8: "uint8",
    ScalarType.Int8: "int8",
    ScalarType.UInt16: "uint16",
    ScalarType.Int16: "int16",
    ScalarType.UInt32: "uint32",
    ScalarType.Int32: "int32",
    ScalarType.UInt64: "uint64",
    ScalarType.Int64: "int64",
    ScalarType.Float16: "float16",
    ScalarType.BFloat16: "float32",
    ScalarType.Float32: "float32",
    ScalarType.Float64: "float64",
    ScalarType.ComplexFloat32: "complex64",
    ScalarType.ComplexFloat64: "complex128",
    ScalarType.Float8E4M3: "float32",
    ScalarType.Float8E5M2: "float32",
    ScalarType.Float8E4M3Fnuz: "float32",
    ScalarType.Float8E5M2Fnuz: "float32",
    ScalarType.Float6E2M3: "float32",
    ScalarType.Float6E3M2: "float32",
    ScalarType.Float4E2M1: "float32",
    ScalarType.Int4: "int8",
    ScalarType.E8M0: "float32",
    ScalarType.E8M0Zero: "float32",
    ScalarType.E5M3: "float32",
    ScalarType.E4M3: "float32",
}

_NATIVE_NUMPY_DTYPES = {
    "bool",
    "uint8",
    "int8",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "uint64",
    "int64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
}


def default_decoded_dtype(scalar_type) -> np.dtype:
    """Return the default NumPy dtype for decoded values of scalar_type.

    This describes the owning array returned by to_numpy, not tensor.storage's
    encoded or packed representation.
    """

    import numpy as np

    try:
        return np.dtype(_DEFAULT_DECODED_DTYPES[scalar_type])
    except KeyError as error:
        raise RuntimeError(
            f"No default decoded NumPy dtype for scalar type {scalar_type!r}"
        ) from error


def from_numpy(array: np.ndarray):
    """Copy native NumPy encodings into compact, last-dimension-fastest storage.

    Use from_numpy_converted to store the values in a different ScalarType.
    """

    import numpy as np

    values = np.asarray(array)
    if not values.dtype.isnative or values.dtype.name not in _NATIVE_NUMPY_DTYPES:
        raise RuntimeError(
            f"NumPy dtype {values.dtype} has no exact ScalarType; use from_numpy_converted"
        )
    return Tensor.from_numpy(np.asarray(values, order="C"))


def from_numpy_converted(array: np.ndarray, scalar_type, options):
    """Create an owning tensor of scalar_type by converting NumPy values with options."""

    import numpy as np

    values = np.asarray(array)
    flat = values.reshape(-1)
    shape = list(values.shape)
    if np.issubdtype(values.dtype, np.complexfloating):
        return Tensor.from_complex_values(
            scalar_type, shape, [complex(value) for value in flat], options
        )
    if np.issubdtype(values.dtype, np.signedinteger):
        return Tensor.from_signed_values(
            scalar_type, shape, [int(value) for value in flat], options
        )
    if np.issubdtype(values.dtype, np.unsignedinteger) or values.dtype == np.bool_:
        return Tensor.from_unsigned_values(
            scalar_type, shape, [int(value) for value in flat], options
        )
    return Tensor.from_values(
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

    import numpy as np

    return np.asarray(tensor.values, dtype=dtype).reshape(tensor.shape)
