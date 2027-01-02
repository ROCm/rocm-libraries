/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
// No target has an xfloat32_t accumulator, so mma_sync with an xfloat32_t accumulator
// fails to compile on every target instead of leaving the accumulator unchanged
// (ROCM-37580). xfloat32_t inputs accumulate in float32_t.
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;

__global__ void mmaXFloat32Accumulator(xfloat32_t const* a, xfloat32_t const* b, xfloat32_t* c)
{
    fragment<matrix_a, 16, 16, 8, xfloat32_t, row_major> fragA;
    fragment<matrix_b, 16, 16, 8, xfloat32_t, col_major> fragB;
    fragment<accumulator, 16, 16, 8, xfloat32_t>         fragC;
    load_matrix_sync(fragA, a, 8);
    load_matrix_sync(fragB, b, 8);
    load_matrix_sync(fragC, c, 16, mem_row_major);
    mma_sync(fragC, fragA, fragB, fragC);
    store_matrix_sync(c, fragC, 16, mem_row_major);
}
