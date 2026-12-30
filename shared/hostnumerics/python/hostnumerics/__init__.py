# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from . import _hostnumerics as _native
from ._hostnumerics import *  # noqa: F403
from ._hostnumerics import __version__ as __version__
from ._numpy import (
    copy_from_numpy as copy_from_numpy,
    copy_from_numpy_converted as copy_from_numpy_converted,
    decode_to_numpy as decode_to_numpy,
    default_decoded_dtype as default_decoded_dtype,
)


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
    backend,
    compute_type_a=None,
    compute_type_b=None,
    math_mode=_native.MathMode.Default,
    block_scale_a=None,
    block_scale_b=None,
    pre_quantization_scales_a=None,
    pre_quantization_scales_b=None,
    accumulation_rounding=_native.AccumulationRounding.TypeDefault,
    conjugate_a=False,
    conjugate_b=False,
    output_layout=None,
):
    """Return the matrix product of two rank-two tensors.

    The default output layout is compact with the last dimension fastest.
    By default the operands retain their input types and the accumulator
    type determines rounding.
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
    backend,
    compute_type_a=None,
    compute_type_b=None,
    math_mode=_native.MathMode.Default,
    indices=None,
    index_order=None,
    block_scale_a=None,
    block_scale_b=None,
    pre_quantization_scales_a=None,
    pre_quantization_scales_b=None,
    accumulation_rounding=_native.AccumulationRounding.TypeDefault,
    conjugate_a=False,
    conjugate_b=False,
):
    """Write the matrix product of two rank-two tensors into output.

    Omit both ``indices`` and ``index_order`` to write the complete product.
    Supply both to write selected elements, leaving all other storage untouched.
    ``block_scale_a`` and ``block_scale_b`` are ``MatmulBlockScale`` values or ``None``.
    """

    if (indices is None) != (index_order is None):
        raise TypeError("indices and index_order must be supplied together")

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
    if indices is None:
        return _native._matmul_into(a, b, output, options, backend)
    return _native._matmul_into(a, b, output, options, indices, index_order, backend)


__all__ = [
    "__version__",
    *(name for name in dir(_native) if not name.startswith("_")),
    "copy_from_numpy",
    "copy_from_numpy_converted",
    "decode_to_numpy",
    "default_decoded_dtype",
    "matmul",
    "matmul_into",
]
