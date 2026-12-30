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
// apply_fragment must not compile for fragments that do not hold the same data. It used to
// cast them when their register layouts matched, e.g., accumulators of any size, and
// returned wrong data. The case is selected with one of:
// - ROCWMMA_TEST_SIZE_MISMATCH: accumulator 16x16 to accumulator 32x32
// - ROCWMMA_TEST_CONTEXT_MISMATCH: matrix_a 16x16x32 to accumulator 16x32
// - ROCWMMA_TEST_SCHEDULER_MISMATCH: cooperative row-major to cooperative col-major waves
// - ROCWMMA_TEST_PADDED_SIZE_MISMATCH: accumulator 15x16 to accumulator 16x16. Both are padded
//   to the same 16x16 tile, with the same register layout and size.
#include <rocwmma/rocwmma.hpp>
#include <rocwmma/rocwmma_transforms.hpp>

namespace rocwmma
{
#if defined(ROCWMMA_TEST_SIZE_MISMATCH)
    using SrcFragT = fragment<accumulator, 16u, 16u, 16u, float32_t, row_major>;
    using DstFragT = fragment<accumulator, 32u, 32u, 16u, float32_t, row_major>;
#elif defined(ROCWMMA_TEST_CONTEXT_MISMATCH)
    using SrcFragT = fragment<matrix_a, 16u, 16u, 32u, float32_t, row_major>;
    using DstFragT = fragment<accumulator, 16u, 32u, 16u, float32_t, row_major>;
#elif defined(ROCWMMA_TEST_SCHEDULER_MISMATCH)
    using SrcFragT = fragment<matrix_a,
                              64u,
                              16u,
                              32u,
                              float32_t,
                              row_major,
                              fragment_scheduler::coop_row_major_2d<128u, 1u>>;
    using DstFragT = fragment<matrix_a,
                              64u,
                              16u,
                              32u,
                              float32_t,
                              row_major,
                              fragment_scheduler::coop_col_major_2d<128u, 1u>>;
#elif defined(ROCWMMA_TEST_PADDED_SIZE_MISMATCH)
    using SrcFragT = fragment<accumulator, 15u, 16u, 16u, float32_t, row_major>;
    using DstFragT = fragment<accumulator, 16u, 16u, 16u, float32_t, row_major>;
#else
#error "Select a test case"
#endif

    __global__ void applyFragmentMismatch(float32_t const* in, float32_t* out)
    {
        SrcFragT src;
        load_matrix_sync(src, in, 64u);
        store_matrix_sync(out, apply_fragment<DstFragT>(src), 64u);
    }
}
