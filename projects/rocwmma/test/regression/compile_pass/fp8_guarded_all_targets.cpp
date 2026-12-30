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
// fp8 fragments guarded by ROCWMMA_FP8 and ROCWMMA_FP8_FNUZ build for every target
// in one binary. Each target uses only the fp8 types that it supports, and the host
// pass sees both (ROCM-37583).
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;

template <typename DataT>
__device__ void loadStoreFp8(DataT const* a, DataT* b)
{
    fragment<matrix_a, 16, 16, 32, DataT, row_major> fragA;
    load_matrix_sync(fragA, a, 32);
    store_matrix_sync(b, fragA, 32);
}

__global__ void fp8Ocp(float8_t const* a, float8_t* b)
{
#if ROCWMMA_FP8
    loadStoreFp8(a, b);
#endif // ROCWMMA_FP8
}

__global__ void fp8Fnuz(float8_fnuz_t const* a, float8_fnuz_t* b)
{
#if ROCWMMA_FP8_FNUZ
    loadStoreFp8(a, b);
#endif // ROCWMMA_FP8_FNUZ
}
