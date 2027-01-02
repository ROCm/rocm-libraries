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
// Mixed fp8 x bf8 mma_sync builds for every target with such mma instructions:
// float8_t x bfloat8_t on gfx950, gfx1200 and gfx1201, and float8_fnuz_t x
// bfloat8_fnuz_t on gfx942. The kernels have no architecture guard, as in
// application code, so the host pass compiles them too. The host pass used to fail
// on gfx12 (ROCM-36465), and the gfx942 and gfx950 device passes (ROCM-37581),
// with "Input fragment register layouts do not match". Each fp8 format is only
// available on its targets, so its kernels are compiled where rocWMMA enables it.
// CMakeLists.txt builds this file for gfx942, gfx950, gfx1200 and gfx1201 only.
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;

template <typename InputTA, typename InputTB, uint32_t BlockM, uint32_t BlockK>
__device__ void mixedFp8Mma(InputTA const* a, InputTB const* b, float32_t* d)
{
    fragment<matrix_a, BlockM, BlockM, BlockK, InputTA, row_major> fragA;
    fragment<matrix_b, BlockM, BlockM, BlockK, InputTB, col_major> fragB;
    fragment<accumulator, BlockM, BlockM, BlockK, float32_t>       fragC;
    load_matrix_sync(fragA, a, BlockK);
    load_matrix_sync(fragB, b, BlockK);
    fill_fragment(fragC, 0.0f);
    mma_sync(fragC, fragA, fragB, fragC);
    store_matrix_sync(d, fragC, BlockM, mem_row_major);
}

// 16x16 with two K values on every target, and 32x32 on gfx9.
template <typename InputTA, typename InputTB>
__device__ void mixedFp8Mmas(InputTA const* a, InputTB const* b, float32_t* d)
{
    mixedFp8Mma<InputTA, InputTB, 16u, 16u>(a, b, d);
    mixedFp8Mma<InputTA, InputTB, 16u, 32u>(a, b, d);
#if ROCWMMA_BLOCK_DIM_32_SUPPORTED
    mixedFp8Mma<InputTA, InputTB, 32u, 16u>(a, b, d);
#endif // ROCWMMA_BLOCK_DIM_32_SUPPORTED
}

#if ROCWMMA_FP8
__global__ void mixedFp8Bf8(float8_t const* a, bfloat8_t const* b, float32_t* d)
{
    mixedFp8Mmas(a, b, d);
}

__global__ void mixedBf8Fp8(bfloat8_t const* a, float8_t const* b, float32_t* d)
{
    mixedFp8Mmas(a, b, d);
}
#endif // ROCWMMA_FP8

#if ROCWMMA_FP8_FNUZ
__global__ void mixedFp8Bf8Fnuz(float8_fnuz_t const* a, bfloat8_fnuz_t const* b, float32_t* d)
{
    mixedFp8Mmas(a, b, d);
}

__global__ void mixedBf8Fp8Fnuz(bfloat8_fnuz_t const* a, float8_fnuz_t const* b, float32_t* d)
{
    mixedFp8Mmas(a, b, d);
}
#endif // ROCWMMA_FP8_FNUZ
