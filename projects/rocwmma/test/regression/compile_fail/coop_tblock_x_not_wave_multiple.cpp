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
// A cooperative fragment scheduler whose TBlockX is not a multiple of the wave size
// fails to compile (ROCM-37587). The waves past the last whole wave would get out of
// range indices and access memory outside of the fragment. TBlockX is 1.5 waves on
// every target: 96 with wave64 and 48 with wave32.
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;

constexpr uint32_t TBlockX = Constants::AMDGCN_WAVE_SIZE * 3u / 2u;

__global__ void coopTBlockXNotWaveMultiple(float16_t const* a, float16_t* b)
{
    fragment<matrix_a,
             16,
             16,
             64,
             float16_t,
             row_major,
             fragment_scheduler::coop_row_major_2d<TBlockX, 1u>>
        fragA;
    load_matrix_sync(fragA, a, 64);
    store_matrix_sync(b, fragA, 64);
}
