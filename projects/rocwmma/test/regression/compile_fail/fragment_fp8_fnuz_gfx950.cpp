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
// A fragment of a FNUZ fp8 type on gfx950, which supports only the OCP fp8 types,
// fails with a message that names the supported targets instead of errors from
// HIP vector type internals (ROCM-37583). Only the gfx950 device pass uses the type.
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;

__global__ void fp8FnuzOnGfx950(float8_fnuz_t const* a, float8_fnuz_t* b)
{
#if ROCWMMA_ARCH_GFX950
    fragment<matrix_a, 16, 16, 32, float8_fnuz_t, row_major> fragA;
    load_matrix_sync(fragA, a, 32);
    store_matrix_sync(b, fragA, 32);
#endif // ROCWMMA_ARCH_GFX950
}
