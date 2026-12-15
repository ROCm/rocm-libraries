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

#include <cstdint>
#include <hip/hip_runtime.h>

// Offset of element (row, col) of an n x n triangular matrix stored in column-major packed format.
// The result is only a valid offset when (row, col) lies in the stored triangle:
// row <= col for upper, row >= col for lower.
// Computed in 64-bit: col * (col + 1) and col * (2n - col + 1) overflow int32 for n > 46340.
__forceinline__ __device__ __host__ int64_t rocblas_packed_matrix_index(bool    is_upper,
                                                                        int64_t n,
                                                                        int64_t row,
                                                                        int64_t col)
{
    return is_upper ? (col * (col + 1)) / 2 + row : (col * (2 * n - col + 1)) / 2 + (row - col);
}

// Same as above, addressing the transpose: returns the offset of element (col, row).
__forceinline__ __device__ __host__ int64_t rocblas_packed_matrix_index(
    bool is_upper, bool is_transpose, int64_t n, int64_t row, int64_t col)
{
    return is_transpose ? rocblas_packed_matrix_index(is_upper, n, col, row)
                        : rocblas_packed_matrix_index(is_upper, n, row, col);
}
