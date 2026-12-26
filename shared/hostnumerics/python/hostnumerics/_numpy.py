# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from ._hostnumerics import (
    Layout,
    ScalarCategory,
    ScalarConversionOptions,
    ScalarType,
    Shape,
    Tensor,
    scalar_type_info,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import DTypeLike

_NATIVE_TYPES = {
    "bool": ScalarType.Boolean,
    "uint8": ScalarType.UInt8,
    "int8": ScalarType.Int8,
    "uint16": ScalarType.UInt16,
    "int16": ScalarType.Int16,
    "uint32": ScalarType.UInt32,
    "int32": ScalarType.Int32,
    "uint64": ScalarType.UInt64,
    "int64": ScalarType.Int64,
    "float16": ScalarType.Float16,
    "float32": ScalarType.Float32,
    "float64": ScalarType.Float64,
    "complex64": ScalarType.ComplexFloat32,
    "complex128": ScalarType.ComplexFloat64,
}

_ML_TYPES = {
    "int4": ScalarType.Int4,
    "uint4": ScalarType.UInt4,
    "bfloat16": ScalarType.BFloat16,
    "float4_e2m1fn": ScalarType.Float4E2M1,
    "float6_e2m3fn": ScalarType.Float6E2M3,
    "float6_e3m2fn": ScalarType.Float6E3M2,
    "float8_e4m3fn": ScalarType.Float8E4M3,
    "float8_e5m2": ScalarType.Float8E5M2,
    "float8_e4m3fnuz": ScalarType.Float8E4M3Fnuz,
    "float8_e5m2fnuz": ScalarType.Float8E5M2Fnuz,
    "float8_e8m0fnu": ScalarType.E8M0,
}

_DECODED_DTYPES = {scalar_type: name for name, scalar_type in _NATIVE_TYPES.items()}
_DECODED_DTYPES[ScalarType.Int4] = "int8"
_DECODED_DTYPES[ScalarType.UInt4] = "uint8"
# NumPy has no complex type with 16-bit components; complex64 holds every value exactly.
_DECODED_DTYPES[ScalarType.ComplexFloat16] = "complex64"
_DECODED_DTYPES[ScalarType.ComplexBFloat16] = "complex64"


def default_decoded_dtype(scalar_type: ScalarType) -> np.dtype:
    """Return the NumPy container dtype used by decode_to_numpy."""
    import numpy as np

    if scalar_type in _DECODED_DTYPES:
        return np.dtype(_DECODED_DTYPES[scalar_type])
    if scalar_type_info(scalar_type).category == ScalarCategory.FloatingPoint:
        return np.dtype("float32")
    raise ValueError(f"No decoded NumPy dtype for {scalar_type!r}")


def _storage_type(dtype):
    import numpy as np

    if not dtype.isnative:
        raise ValueError("Exact NumPy import requires native byte order.")
    name = dtype.name
    if name in _NATIVE_TYPES and dtype == np.dtype(name):
        return _NATIVE_TYPES[name]
    if name in _ML_TYPES:
        import ml_dtypes

        if dtype.type is getattr(ml_dtypes, name):
            return _ML_TYPES[name]
    raise TypeError(f"Unsupported NumPy source dtype {dtype}.")


def _preserve_strides(raw, shape):
    import numpy as np

    if any(stride % raw.itemsize for stride in raw.strides):
        raise ValueError(
            "Preserving strides requires byte strides divisible by the item size."
        )
    strides = [stride // raw.itemsize for stride in raw.strides]
    bounds = Layout(shape, strides, 0).element_bounds()
    if bounds is None:
        return Layout(shape, strides, 0), raw.ravel()
    low, high = bounds
    layout = Layout(shape, strides, -low)
    if raw.flags.c_contiguous or raw.flags.f_contiguous:
        return layout, raw.ravel(order="K")

    storage = np.zeros(high - low + 1, dtype=raw.dtype)
    # Every position on a broadcast axis addresses the same element.
    unique = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in strides)
    source = raw[unique]
    destination = np.ndarray(
        source.shape,
        dtype=raw.dtype,
        buffer=storage,
        offset=layout.offset * raw.itemsize,
        strides=raw.strides,
    )
    np.copyto(destination, source, casting="no")
    return layout, storage


def copy_from_numpy(
    array: np.ndarray, *, layout: Literal["compact", "preserve"]
) -> Tensor:
    """Copy an ndarray's exact scalar encodings into an independent Tensor.

    layout="compact" packs the logical elements in C order. layout="preserve"
    keeps the ndarray's signed element strides, including singleton and empty
    axes, and sets unused backing bytes or bits to zero. The lowest addressed
    element starts at offset zero. Use Tensor.from_storage for explicit padding.

    Native bool, integer, float and complex dtypes and the matching ml_dtypes
    BF16, FP8, E8M0, FP4, FP6, Int4 and UInt4 formats are supported. Sub-byte codes
    occupy one byte each in NumPy and are packed in Tensor storage.
    """
    import numpy as np

    if not isinstance(array, np.ndarray):
        raise TypeError("copy_from_numpy requires a NumPy ndarray.")
    array = np.asarray(array)
    scalar_type = _storage_type(array.dtype)
    shape = Shape(array.shape)
    # Copy encodings, including NaN payloads and noncanonical boolean bytes.
    raw = array.view(f"V{array.itemsize}")
    if layout == "compact":
        tensor_layout = Layout.contiguous_last_dimension_fastest(shape)
        storage = raw.ravel(order="C")
    elif layout == "preserve":
        tensor_layout, storage = _preserve_strides(raw, shape)
    else:
        raise ValueError('layout must be "compact" or "preserve".')

    bits = scalar_type_info(scalar_type).storage_bits
    if bits < 8:
        codes = storage.view(np.uint8).reshape(-1, 1)
        low_bits = np.unpackbits(codes, axis=1, count=bits, bitorder="little")
        storage = np.packbits(low_bits, bitorder="little")
    return Tensor.from_storage(scalar_type, tensor_layout, storage)


def copy_from_numpy_converted(
    array: np.ndarray, scalar_type: ScalarType, options: ScalarConversionOptions
) -> Tensor:
    """Copy ndarray values in C order, converting from their source dtype with Core."""
    import numpy as np

    if not isinstance(array, np.ndarray):
        raise TypeError("copy_from_numpy_converted requires a NumPy ndarray.")
    values = np.asarray(array)
    if not values.dtype.isnative:
        values = values.astype(values.dtype.newbyteorder("="), casting="equiv")
    return copy_from_numpy(values, layout="compact").to(scalar_type, options)


def decode_to_numpy(tensor: Tensor, dtype: DTypeLike | None = None) -> np.ndarray:
    """Copy logical values into an independent ndarray in C order.

    dtype selects the decoded output container. By default native types retain
    their dtype, Int4 uses int8, UInt4 uses uint8, custom floating formats use float32,
    and ComplexFloat16 and ComplexBFloat16 use complex64.
    tensor.storage exposes the original encoded backing bytes.
    """
    import numpy as np

    if dtype is None:
        dtype = default_decoded_dtype(tensor.type)
    return np.asarray(tensor.values, dtype=dtype).reshape(tensor.shape)
