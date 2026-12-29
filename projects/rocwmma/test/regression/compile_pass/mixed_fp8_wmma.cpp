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
// Mixed float8_t x bfloat8_t mma_sync builds for gfx1200 and gfx1201. The
// kernels have no architecture guard, as in application code, so the host pass
// compiles them too. The host pass used to fail with "Input fragment register
// layouts do not match". CMakeLists.txt builds this file for gfx1200 and
// gfx1201 only.
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;

template <typename InputTA, typename InputTB>
__device__ void mixedFp8Mma(InputTA const* a, InputTB const* b, float32_t* d)
{
    fragment<matrix_a, 16, 16, 16, InputTA, row_major> fragA;
    fragment<matrix_b, 16, 16, 16, InputTB, col_major> fragB;
    fragment<accumulator, 16, 16, 16, float32_t>       fragC;
    load_matrix_sync(fragA, a, 16);
    load_matrix_sync(fragB, b, 16);
    fill_fragment(fragC, 0.0f);
    mma_sync(fragC, fragA, fragB, fragC);
    store_matrix_sync(d, fragC, 16, mem_row_major);
}

__global__ void mixedFp8Bf8(float8_t const* a, bfloat8_t const* b, float32_t* d)
{
    mixedFp8Mma(a, b, d);
}

__global__ void mixedBf8Fp8(bfloat8_t const* a, float8_t const* b, float32_t* d)
{
    mixedFp8Mma(a, b, d);
}
