/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 * ************************************************************************ */

#pragma once

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

// Index helpers for the matrix storage formats used by the BLAS kernels.
// I is the caller's index type. Terms bounded by the matrix size stay in I and only the
// products are widened, so offsets are 64-bit (col * (col + 1) overflows int32 for n > 46340)
// without paying for 64 x 64-bit multiplies.

/*******************************************************************************
 * Packed triangle storage (AP): the stored triangle of an n x n matrix, column by column.
 * The result is only a valid offset when (row, col) lies in the stored triangle:
 * row <= col for upper, row >= col for lower.
 ******************************************************************************/

// Offset of (row, col) in packed upper triangle storage; independent of n.
template <typename I>
__forceinline__ __device__ __host__ int64_t rocblas_packed_triangle_upper_index(I row, I col)
{
    return (int64_t(col) * (col + 1)) / 2 + row;
}

// Offset of (row, col) in packed lower triangle storage of an n x n matrix.
template <typename I>
__forceinline__ __device__ __host__ int64_t rocblas_packed_triangle_lower_index(I n, I row, I col)
{
    return (int64_t(col) * (2 * n - col + 1)) / 2 + (row - col);
}

// Offset of (row, col) in packed triangle storage when the triangle is only known at runtime.
// Selects the factors rather than the results, so a single multiply is emitted.
template <typename I>
__forceinline__ __device__ __host__ int64_t
    rocblas_packed_triangle_index(bool is_upper, I n, I row, I col)
{
    return (int64_t(col) * (is_upper ? col + 1 : 2 * n - col + 1)) / 2
           + (is_upper ? row : row - col);
}

// Offset of element (row, col) of op(A), where the triangle A is in packed storage:
// with is_transpose (transpose or conjugate transpose) the element is read at (col, row) of A.
template <typename I>
__forceinline__ __device__ __host__ int64_t
    rocblas_packed_triangle_index(bool is_upper, bool is_transpose, I n, I row, I col)
{
    return is_transpose ? rocblas_packed_triangle_index(is_upper, n, col, row)
                        : rocblas_packed_triangle_index(is_upper, n, row, col);
}

// Inverse of rocblas_packed_triangle_upper_index: (row, col) of the element at offset idx.
// Exact for idx < 2^51 (n < 2^26); beyond that the double estimate of col can be off by one.
template <typename I>
__forceinline__ __device__ __host__ void
    rocblas_packed_triangle_upper_coords(int64_t idx, I& row, I& col)
{
    I c = I((sqrt(8 * double(idx) + 1) - 1) / 2);
    row = I(idx - (int64_t(c) * (c + 1)) / 2);
    col = c;
}

// Inverse of rocblas_packed_triangle_lower_index: (row, col) of the element at offset idx.
// Walking packed lower storage backwards visits the mirrored packed upper storage forwards.
template <typename I>
__forceinline__ __device__ __host__ void
    rocblas_packed_triangle_lower_coords(I n, int64_t idx, I& row, I& col)
{
    rocblas_packed_triangle_upper_coords((int64_t(n) * (n + 1)) / 2 - 1 - idx, row, col);
    row = n - 1 - row;
    col = n - 1 - col;
}

// Inverse of rocblas_packed_triangle_index when the triangle is only known at runtime.
// Selects the offset rather than the coordinates, so a single square root is emitted.
template <typename I>
__forceinline__ __device__ __host__ void
    rocblas_packed_triangle_coords(bool is_upper, I n, int64_t idx, I& row, I& col)
{
    rocblas_packed_triangle_upper_coords(
        is_upper ? idx : (int64_t(n) * (n + 1)) / 2 - 1 - idx, row, col);
    if(!is_upper)
    {
        row = n - 1 - row;
        col = n - 1 - col;
    }
}

/*******************************************************************************
 * Banded triangle storage: the k super- or sub-diagonals of a triangular, symmetric or
 * Hermitian band matrix, each column stored in an lda-strided column.
 * The result is only a valid offset when (row, col) lies in the band:
 * col - k <= row <= col for upper, col <= row <= col + k for lower.
 ******************************************************************************/

// Offset of (row, col) in upper banded triangle storage with k super-diagonals; the diagonal is band row k.
template <typename I>
__forceinline__ __device__ __host__ int64_t
    rocblas_banded_triangle_upper_index(int64_t lda, I k, I row, I col)
{
    return col * lda + (k + (row - col));
}

// Offset of (row, col) in lower banded triangle storage; the diagonal is band row 0.
template <typename I>
__forceinline__ __device__ __host__ int64_t rocblas_banded_triangle_lower_index(int64_t lda,
                                                                                I       row,
                                                                                I       col)
{
    return col * lda + (row - col);
}

// Offset of element (row, col) of op(A), where the triangle A is in banded storage:
// with is_transpose (transpose or conjugate transpose) the element is read at (col, row) of A.
template <typename I>
__forceinline__ __device__ __host__ int64_t
    rocblas_banded_triangle_index(bool is_upper, bool is_transpose, int64_t lda, I k, I row, I col)
{
    const I r = is_transpose ? col : row;
    const I c = is_transpose ? row : col;
    return is_upper ? rocblas_banded_triangle_upper_index(lda, k, r, c)
                    : rocblas_banded_triangle_lower_index(lda, r, c);
}
