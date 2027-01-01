// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * Leading-dimension (stride) handling shared by the single-problem GEMM ctypes
 * libraries (gemm_ctypes_lib.cpp, streamk_gemm_ctypes_lib.cpp).
 *
 * An operand's leading dimension is the distance, in elements, between consecutive
 * rows of a RowMajor operand or consecutive columns of a ColumnMajor one. It is at
 * least the length of that row/column (the "inner" extent); a larger value
 * describes padded rows or a view sliced out of a wider buffer. Elements between
 * the end of one row and the start of the next are gaps that do not belong to the
 * operand.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

/// One GEMM operand's resolved leading dimension and the buffer it spans.
struct GemmOperandSpan
{
    std::int64_t stride = 0; ///< Leading dimension, in elements.
    std::int64_t inner  = 0; ///< Contiguous extent: cols (RowMajor) or rows (ColumnMajor).
    std::int64_t outer  = 0; ///< Number of rows (RowMajor) or columns (ColumnMajor).
    std::size_t bytes   = 0; ///< Buffer size: ((outer - 1) * stride + inner) elements.

    [[nodiscard]] bool packed() const { return stride == inner; }
};

/**
 * Resolve the leading dimension of a rows x cols operand. `stride_in <= 0` selects
 * the packed one, the value ck_tile::get_default_stride picks for a stride of 0.
 * Returns false when the operand is empty, a requested stride is shorter than the
 * inner extent or does not fit the kernel's int32 ck_tile::index_t, or the buffer
 * size overflows size_t.
 */
[[nodiscard]] inline bool resolve_gemm_operand(std::int64_t rows,
                                               std::int64_t cols,
                                               bool row_major,
                                               std::int64_t stride_in,
                                               std::size_t elem_bytes,
                                               GemmOperandSpan& out)
{
    if(rows <= 0 || cols <= 0)
        return false;

    const std::int64_t inner = row_major ? cols : rows;
    const std::int64_t outer = row_major ? rows : cols;

    std::int64_t stride = inner;
    if(stride_in > 0)
    {
        if(stride_in < inner || stride_in > std::numeric_limits<std::int32_t>::max())
            return false;
        stride = stride_in;
    }

    std::size_t elems = 0;
    std::size_t bytes = 0;
    if(__builtin_mul_overflow(
           static_cast<std::size_t>(outer - 1), static_cast<std::size_t>(stride), &elems) ||
       __builtin_add_overflow(elems, static_cast<std::size_t>(inner), &elems) ||
       __builtin_mul_overflow(elems, elem_bytes, &bytes))
        return false;

    out.stride = stride;
    out.inner  = inner;
    out.outer  = outer;
    out.bytes  = bytes;
    return true;
}

/**
 * Copy an operand's elements from `src` to `dst`, both laid out as `span`, and
 * leave the gaps of `dst` untouched. The output operand is copied back this way so
 * a C that is a view into a wider caller buffer keeps the data around it.
 */
inline void
copy_gemm_operand(void* dst, const void* src, const GemmOperandSpan& span, std::size_t elem_bytes)
{
    if(span.packed())
    {
        std::memcpy(dst, src, span.bytes);
        return;
    }

    auto* d                     = static_cast<unsigned char*>(dst);
    const auto* s               = static_cast<const unsigned char*>(src);
    const std::size_t row_bytes = static_cast<std::size_t>(span.inner) * elem_bytes;
    const std::size_t row_step  = static_cast<std::size_t>(span.stride) * elem_bytes;
    for(std::int64_t i = 0; i < span.outer; ++i)
    {
        const std::size_t offset = static_cast<std::size_t>(i) * row_step;
        std::memcpy(d + offset, s + offset, row_bytes);
    }
}
