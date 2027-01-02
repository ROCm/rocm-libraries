# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Descriptor-driven packed transport, expanded before IR serialization."""

from __future__ import annotations

from collections.abc import Callable
from math import gcd

from ..core.dtypes import dtype_info
from ..core.ir import (
    I8,
    I16,
    I32,
    I64,
    IRBuilder,
    Type,
    Value,
    VectorType,
    dtype_to_ir_type,
)
from ..core.storage import (
    FragmentPacking,
    MatrixFragmentLayout,
    element_bytes,
    is_register_packed,
    register_packing,
    storage_dtype,
    storage_group,
)


def storage_ir_type(dtype: str) -> Type:
    """The unit a pointer to a ``dtype`` tensor in memory addresses: the byte for a sub-byte
    dtype, since memory is byte addressed, else its storage element (:func:`storage_element_type`):
    ``i32`` for tf32, ``i8`` for e8m0, the dtype itself for every arithmetic type. It differs from
    :func:`storage_element_type` only for a sub-byte dtype, which registers and LDS hold in i32
    words but a pointer addresses by the byte."""
    info = dtype_info(dtype)
    if info.encoded_bits % 8:
        return I8
    return dtype_to_ir_type(storage_dtype(info.name))


def storage_element_type(dtype: Type) -> Type:
    """The scalar IR type registers and LDS words of ``dtype`` are held in
    (:func:`rocke.core.storage.storage_dtype`): ``i32`` for a register-packed sub-byte dtype and
    for tf32, ``i8`` for e8m0 and e5m3, ``dtype`` itself otherwise. A pointer into global memory
    addresses :func:`storage_ir_type` units instead, the byte for a sub-byte dtype."""
    return dtype_to_ir_type(storage_dtype(dtype.name))


def storage_unit_bytes(dtype: Type) -> int:
    """Bytes of one :func:`storage_element_type` unit of ``dtype``, the unit the tiling verbs move
    in memory, and its natural alignment: the element's own bytes for a dtype held one to one, 4
    for tf32 and for a packed sub-byte dtype, whose units are 32-bit words."""
    return element_bytes(storage_dtype(dtype.name))


def storage_vector_type(dtype: Type, count: int) -> VectorType:
    """The vector type that holds ``count`` elements of ``dtype`` in registers:
    ``vec<storage_element_type(dtype) x count>`` for a dtype held one to one, else the
    ``core.storage.register_packing`` words, so ``fp4e2m1`` x 32 is ``vec<i32x4>``. A packed
    ``count`` that leaves a word partly filled raises ``ValueError``."""
    packing = register_packing(dtype.name, count)
    if packing is not None:
        return VectorType(I32, packing.carrier_count)
    return VectorType(storage_element_type(dtype), count)


def emit_offset_to_storage(
    b: IRBuilder, dtype: Type, offset: Value, constant: Callable[[int], Value]
) -> Value:
    """The IR counterpart of :func:`rocke.core.storage.offset_to_storage`: ``offset``, a count or
    offset of ``dtype`` elements that is a whole number of the dtype's word groups, in
    :func:`storage_element_type` units. A dtype held one to one emits nothing. A packed one is
    divided by the elements of one whole-word group before it is multiplied by that group's words,
    ``(offset / 16) * 3`` at 6 bits: exact on whole groups, and it never overflows where ``offset``
    does not, as multiplying first would past a third of the i32 range at 6 bits. ``constant``
    builds a constant of ``offset``'s integer type (``b.const_i32`` or ``b.const_i64``).
    """
    group_elements, group_units = storage_group(dtype.name)
    if group_elements == 1:
        return offset
    groups = b.div(offset, constant(group_elements))
    return groups if group_units == 1 else b.mul(groups, constant(group_units))


def mma_operand_ir_type(dtype: str, count: int) -> VectorType:
    """The vector type ``IRBuilder.mma`` takes for ``count`` A or B elements of ``dtype``.

    A sub-byte dtype has no IR value type, so its elements reach the instruction as their packed
    words (:func:`storage_vector_type`). Every other dtype is the logical vector
    ``vec<dtype x count>``; the backend reinterprets it as the instruction's register type.
    ``count`` counts logical elements in both cases, so ``fp4e2m1`` x 32 is ``vec<i32x4>`` and
    ``fp8e4m3`` x 32 is ``vec<fp8e4m3x32>``.
    """
    logical = dtype_to_ir_type(dtype)
    if is_register_packed(dtype):
        return storage_vector_type(logical, count)
    return VectorType(logical, count)


def load_matrix_fragment(
    b: IRBuilder,
    ptr: Value,
    row_base: Value,
    lane_group: Value,
    k0: int,
    *,
    dtype: str,
    layout: MatrixFragmentLayout,
    carrier_type: Type = I32,
    alignment_bytes: int = 1,
) -> Value:
    """Load complete chunks from a caller-selected row into carrier registers.

    row_base counts pointer storage units; alignment_bytes is the guaranteed
    alignment at that row address, before k0 and lane/chunk offsets. The caller
    owns tensor indexing and allocation bounds, including empty/partial rows.
    lane_group comes from the atom's lane mapping. k0 must address a whole
    pointer unit. TensorDescriptor/TensorView integration is deferred.
    """
    if alignment_bytes <= 0 or alignment_bytes & (alignment_bytes - 1):
        raise ValueError("alignment_bytes must be a positive power of two")
    packing = layout.fragment
    if not (0 < packing.count <= 0x7FFFFFFF and packing.carrier_count <= 0x7FFFFFFF):
        raise ValueError("invalid matrix fragment chunk layout")
    unit_type = storage_ir_type(dtype)
    unit_bytes = dtype_info(unit_type.name).encoded_bits // 8
    if ptr.type.pointee != unit_type:
        raise ValueError("matrix pointer storage type mismatch")
    if dtype_info(dtype).encoded_bits != packing.packing.element_bits:
        raise ValueError("matrix dtype and packing width mismatch")
    origin_bits = packing.packing.bit_offset(k0)
    if origin_bits % (8 * unit_bytes) or layout.chunk_bytes % unit_bytes:
        raise ValueError("matrix fragment is not aligned to pointer storage units")
    if dtype_info(carrier_type.name).encoded_bits != packing.carrier_bits:
        raise ValueError("matrix carrier type width mismatch")
    if packing.payload_bits % packing.carrier_bits:
        raise ValueError("matrix fragment payload must occupy whole carriers")
    padding = packing.carrier_count - packing.live_carriers
    if padding and carrier_type != I32:
        raise ValueError("padded matrix fragments currently require i32 carriers")
    chunk_units = layout.chunk_bytes // unit_bytes
    origin_bytes = origin_bits // 8
    # Bound the last loaded unit across all chunks and lane groups, including k0.
    if (
        origin_bytes // unit_bytes > 0x7FFFFFFF
        or chunk_units * layout.lane_groups > 0x7FFFFFFF
        or layout.chunks_per_lane
        > (0x80000000 - origin_bytes // unit_bytes) // chunk_units // layout.lane_groups
    ):
        raise ValueError("matrix fragment offset exceeds i32 range")
    alignment = gcd(alignment_bytes, layout.chunk_bytes, origin_bytes)
    # Use 2--4-word vectors; retain storage-element loads for a one-word tail.
    word_loads = (
        unit_bytes == 1
        and carrier_type == I32
        and layout.chunk_bytes % 4 == 0
        and layout.chunk_bytes % 16 != 4
    )
    load_type = I32 if word_loads else unit_type
    load_step = 4 if word_loads else 1
    lane_chunk = b.mul(lane_group, b.const_i32(chunk_units))
    step_base = b.add(row_base, b.const_i32(origin_bytes // unit_bytes))
    chunks = []
    for j in range(layout.chunks_per_lane):
        offset = b.add(
            b.add(step_base, b.const_i32(j * layout.lane_groups * chunk_units)),
            lane_chunk,
        )
        remaining = chunk_units
        consumed = 0
        max_width = 8 if unit_bytes == 4 else 16
        while remaining:
            width = (
                min(4, remaining // 4)
                if word_loads
                else min(max_width, 1 << (remaining.bit_length() - 1))
            )
            at = b.add(offset, b.const_i32(consumed)) if consumed else offset
            load_align = gcd(alignment, consumed * unit_bytes)
            # Form the byte address before loading words; preserve signed i32 offsets.
            load_ptr = b.global_ptr_add(ptr, b.sext(at, I64)) if word_loads else ptr
            load_at = b.const_i32(0) if word_loads else at
            if width == 1:
                value = b.vector_splat(
                    b.global_load(load_ptr, load_at, load_type, align=load_align), 1
                )
            else:
                value = b.global_load_vN(
                    load_ptr, load_at, load_type, width, align=load_align
                )
            chunks.append(value)
            consumed += width * load_step
            remaining -= width * load_step
    payload = chunks[0]
    for chunk in chunks[1:]:
        payload = b.vec_concat(payload, chunk)
    payload_type = VectorType(carrier_type, packing.live_carriers)
    if payload.type != payload_type:
        payload = b.bitcast(payload, payload_type)
    if padding:
        payload = b.vec_concat(payload, b.vector_splat(b.const_i32(0), padding))
    return payload


def pack_fragment_bits(
    b: IRBuilder,
    load_bits: Callable[[int], Value],
    fragment: FragmentPacking,
) -> list[Value]:
    """Pack unsigned encoded patterns into integer carriers, including split fields.

    Encoded fields are at most 32 bits; i64 carriers support eight-byte scale
    words. The loader must return canonical patterns with zero high bits. Tensor
    decoding and numeric quantization are separate operations.
    """
    if fragment.carrier_bits not in (32, 64):
        raise ValueError("IR pattern packing currently requires i32 or i64 carriers")
    if fragment.packing.element_bits > 32:
        raise ValueError(
            "IR pattern packing supports encoded fields of at most 32 bits"
        )
    word_type = I64 if fragment.carrier_bits == 64 else I32
    constant = b.const_i64 if fragment.carrier_bits == 64 else b.const_i32
    words = [constant(0) for _ in range(fragment.carrier_count)]
    for j in range(fragment.count):
        pattern = load_bits(j)
        if pattern.type not in (I8, I16, I32, I64):
            raise ValueError(
                "pattern packing requires unsigned patterns in integer carriers"
            )
        pattern_bits = dtype_info(pattern.type.name).encoded_bits
        if pattern_bits < fragment.packing.element_bits:
            raise ValueError("pattern carrier is smaller than encoded width")
        if pattern_bits < fragment.carrier_bits:
            pattern = b.zext(pattern, word_type)
        elif pattern_bits > fragment.carrier_bits:
            raise ValueError("pattern carrier is wider than output carrier")
        start = fragment.packing.bit_offset(j)
        remaining = fragment.packing.element_bits
        consumed = 0
        while remaining:
            word, shift = divmod(start, fragment.carrier_bits)
            take = min(remaining, fragment.carrier_bits - shift)
            part = b.lshr(pattern, constant(consumed)) if consumed else pattern
            if take < remaining:
                part = b.land(part, constant((1 << take) - 1))
            words[word] = b.lor(words[word], b.shl(part, constant(shift)))
            start += take
            consumed += take
            remaining -= take
    return words
