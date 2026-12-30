/* ************************************************************************
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "rocsparse.h"
#include "rocsparse_common.hpp"
#include "rocsparse_control.hpp"
#include "rocsparse_handle.hpp"
#include "rocsparse_sddmm.hpp"
#include "rocsparse_utility.hpp"

namespace rocsparse
{
    // bid is the wavefront panel of rows (CSR) or columns (CSC) this thread block
    // handles (hipBlockIdx_x, or the grid-stride block index when grid.x was
    // clamped against the device limit). It is always 64-bit so the row/column
    // index cannot wrap for an int64_t index type.
    template <uint32_t            BLOCKSIZE,
              uint32_t            WFSIZE,
              uint32_t            NTHREADS_PER_DOTPRODUCT,
              rocsparse_direction DIRECTION,
              typename T,
              typename I,
              typename J,
              typename A,
              typename B,
              typename C>
    ROCSPARSE_DEVICE_ILF void sddmm_csx_device_wavefront_per_rowcol(int64_t             bid,
                                                                    rocsparse_operation transA,
                                                                    rocsparse_operation transB,
                                                                    rocsparse_order     orderA,
                                                                    rocsparse_order     orderB,
                                                                    J                   M,
                                                                    J                   N,
                                                                    J                   K,
                                                                    I                   nnz,
                                                                    T                   alpha,
                                                                    const A* __restrict__ dense_A,
                                                                    int64_t lda,
                                                                    const B* __restrict__ dense_B,
                                                                    int64_t ldb,
                                                                    T       beta,
                                                                    C* __restrict__ csx_val,
                                                                    const I* __restrict__ csx_ptr,
                                                                    const J* __restrict__ csx_ind,
                                                                    rocsparse_index_base csx_base)
    {
        if(alpha == static_cast<T>(0) && beta == static_cast<T>(1))
        {
            return;
        }

        // Each wavefront treats one row/column.
        static_assert(WFSIZE > 0 && (WFSIZE & (WFSIZE - 1)) == 0, "WFSIZE must be a power of two.");
        static_assert(BLOCKSIZE > 0, "BLOCKSIZE must be positive.");
        static_assert(BLOCKSIZE % WFSIZE == 0, "BLOCKSIZE must be a multiple of WFSIZE.");
        static_assert(WFSIZE % NTHREADS_PER_DOTPRODUCT == 0,
                      "WFSIZE must be a multiple of NTHREADS_PER_DOTPRODUCT.");

        static constexpr uint32_t NUM_SEQS = (WFSIZE / NTHREADS_PER_DOTPRODUCT);
        const uint32_t            tid      = hipThreadIdx_x;
        const uint32_t            wid      = tid / WFSIZE;
        const uint32_t            lid      = tid % WFSIZE;
        const uint32_t            swid     = lid / NTHREADS_PER_DOTPRODUCT;
        const uint32_t            slid     = lid % NTHREADS_PER_DOTPRODUCT;

        const int64_t rowcol = (BLOCKSIZE / WFSIZE) * bid + wid;

        static constexpr bool ROW_ORIENTED = (DIRECTION == rocsparse_direction_row);

        if(rowcol >= ((ROW_ORIENTED) ? M : N))
        {
            return;
        }

        // These strides depend only on the layout/operation, not the batch.
        const int64_t incx = (orderA == rocsparse_order_column)
                                 ? ((transA == rocsparse_operation_none) ? lda : 1)
                                 : ((transA == rocsparse_operation_none) ? 1 : lda);

        const int64_t incy = (orderB == rocsparse_order_column)
                                 ? ((transB == rocsparse_operation_none) ? 1 : ldb)
                                 : ((transB == rocsparse_operation_none) ? ldb : 1);

        const int64_t xinc = (ROW_ORIENTED) ? incx : incy;
        const int64_t yinc = (ROW_ORIENTED) ? incy : incx;

        const I start = csx_ptr[rowcol] - csx_base;
        const I end   = csx_ptr[rowcol + 1] - csx_base;

        if(ROW_ORIENTED)
        {
            const A* x = ((orderA == rocsparse_order_column)
                              ? ((transA == rocsparse_operation_none) ? (dense_A + rowcol)
                                                                      : (dense_A + lda * rowcol))
                              : ((transA == rocsparse_operation_none) ? (dense_A + lda * rowcol)
                                                                      : (dense_A + rowcol)));

            for(I at = start + swid; at < end; at += NUM_SEQS)
            {
                const I  ind = csx_ind[at] - csx_base;
                const B* y   = ((orderB == rocsparse_order_column)
                                    ? ((transB == rocsparse_operation_none) ? (dense_B + ldb * ind)
                                                                            : (dense_B + ind))
                                    : ((transB == rocsparse_operation_none) ? (dense_B + ind)
                                                                            : (dense_B + ldb * ind)));

                T sum = static_cast<T>(0);
                for(J k = slid; k < K; k += NTHREADS_PER_DOTPRODUCT)
                {
                    sum = rocsparse::fma<T>(x[k * xinc], y[k * yinc], sum);
                }

                sum = rocsparse::wfreduce_sum<NTHREADS_PER_DOTPRODUCT>(sum);

                if(slid == NTHREADS_PER_DOTPRODUCT - 1)
                {
                    if(alpha == static_cast<T>(0))
                    {
                        // As in BLAS, A and B do not contribute when alpha is zero.
                        if(beta == static_cast<T>(0))
                        {
                            csx_val[at] = static_cast<T>(0);
                        }
                        else
                        {
                            csx_val[at] = rocsparse::fma<T>(beta, csx_val[at], static_cast<T>(0));
                        }
                    }
                    else if(beta == static_cast<T>(0))
                    {
                        csx_val[at] = alpha * sum;
                    }
                    else
                    {
                        csx_val[at] = rocsparse::fma<T>(beta, csx_val[at], alpha * sum);
                    }
                }
            }
        }
        else
        {
            const B* x = ((orderB == rocsparse_order_column)
                              ? ((transB == rocsparse_operation_none) ? (dense_B + ldb * rowcol)
                                                                      : (dense_B + rowcol))
                              : ((transB == rocsparse_operation_none) ? (dense_B + rowcol)
                                                                      : (dense_B + ldb * rowcol)));

            for(I at = start + swid; at < end; at += NUM_SEQS)
            {
                const I  ind = csx_ind[at] - csx_base;
                const A* y   = ((orderA == rocsparse_order_column)
                                    ? ((transA == rocsparse_operation_none) ? (dense_A + ind)
                                                                            : (dense_A + lda * ind))
                                    : ((transA == rocsparse_operation_none) ? (dense_A + lda * ind)
                                                                            : (dense_A + ind)));

                T sum = static_cast<T>(0);
                for(J k = slid; k < K; k += NTHREADS_PER_DOTPRODUCT)
                {
                    sum = rocsparse::fma<T>(x[k * xinc], y[k * yinc], sum);
                }

                sum = rocsparse::wfreduce_sum<NTHREADS_PER_DOTPRODUCT>(sum);

                if(slid == NTHREADS_PER_DOTPRODUCT - 1)
                {
                    if(alpha == static_cast<T>(0))
                    {
                        // As in BLAS, A and B do not contribute when alpha is zero.
                        if(beta == static_cast<T>(0))
                        {
                            csx_val[at] = static_cast<T>(0);
                        }
                        else
                        {
                            csx_val[at] = rocsparse::fma<T>(beta, csx_val[at], static_cast<T>(0));
                        }
                    }
                    else if(beta == static_cast<T>(0))
                    {
                        csx_val[at] = alpha * sum;
                    }
                    else
                    {
                        csx_val[at] = rocsparse::fma<T>(beta, csx_val[at], alpha * sum);
                    }
                }
            }
        }
    }

    template <uint32_t            BLOCKSIZE,
              uint32_t            WFSIZE,
              uint32_t            NTHREADS_PER_DOTPRODUCT,
              rocsparse_direction DIRECTION,
              bool                GRID_STRIDE,
              typename T,
              typename I,
              typename J,
              typename A,
              typename B,
              typename C>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void sddmm_csx_kernel(rocsparse_operation transA,
                          rocsparse_operation transB,
                          rocsparse_order     orderA,
                          rocsparse_order     orderB,
                          J                   M,
                          J                   N,
                          J                   K,
                          I                   nnz,
                          int64_t             batch_count,
                          ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                          const A* __restrict__ dense_A,
                          int64_t lda,
                          int64_t batch_stride_A,
                          const B* __restrict__ dense_B,
                          int64_t ldb,
                          int64_t batch_stride_B,
                          ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                          C* __restrict__ csx_val,
                          int64_t values_batch_stride_C,
                          const I* __restrict__ csx_ptr,
                          int64_t offsets_batch_stride_C,
                          const J* __restrict__ csx_ind,
                          int64_t              indices_batch_stride_C,
                          rocsparse_index_base csx_base,
                          bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha == static_cast<T>(0) && beta == static_cast<T>(1))
        {
            return;
        }

        // CSR/CSC use two independent per-batch strides (configured by the user
        // via rocsparse_csr_set_strided_batch / rocsparse_csc_set_strided_batch):
        // offsets_batch_stride_C for the row/column offset buffer and
        // indices_batch_stride_C / values_batch_stride_C for the index and value
        // buffers. The caller is therefore required to lay out those buffers with
        // the matching strides, and to broadcast A or B across batches the caller
        // passes batch_stride_A == 0 or batch_stride_B == 0.
        //
        // The host launches GRID_STRIDE = false only when rocsparse::get_grid_size_x
        // did not clamp grid.x, so every wavefront panel has its own thread block
        // and hipBlockIdx_x indexes it directly. When the clamp binds, GRID_STRIDE =
        // true walks the panels in 64 bits with a block-uniform trip count.
        static constexpr int64_t ROWCOLS_PER_BLOCK = static_cast<int64_t>(BLOCKSIZE / WFSIZE);

        for(int64_t batch = hipBlockIdx_y; batch < batch_count; batch += hipGridDim_y)
        {
            const auto process_block = [&](int64_t bid) {
                rocsparse::sddmm_csx_device_wavefront_per_rowcol<BLOCKSIZE,
                                                                 WFSIZE,
                                                                 NTHREADS_PER_DOTPRODUCT,
                                                                 DIRECTION>(
                    bid,
                    transA,
                    transB,
                    orderA,
                    orderB,
                    M,
                    N,
                    K,
                    nnz,
                    alpha,
                    load_pointer(dense_A, batch, batch_stride_A),
                    lda,
                    load_pointer(dense_B, batch, batch_stride_B),
                    ldb,
                    beta,
                    load_pointer(csx_val, batch, values_batch_stride_C),
                    load_pointer(csx_ptr, batch, offsets_batch_stride_C),
                    load_pointer(csx_ind, batch, indices_batch_stride_C),
                    csx_base);
            };

            if constexpr(GRID_STRIDE)
            {
                const int64_t rowcol_bound
                    = static_cast<int64_t>((DIRECTION == rocsparse_direction_row) ? M : N);

                for(int64_t bid = hipBlockIdx_x; bid * ROWCOLS_PER_BLOCK < rowcol_bound;
                    bid += hipGridDim_x)
                {
                    process_block(bid);
                }
            }
            else
            {
                process_block(hipBlockIdx_x);
            }
        }
    }

    template <rocsparse_int       BLOCKSIZE,
              rocsparse_int       NTHREADS_PER_GROUP,
              rocsparse_direction DIRECTION,
              typename T,
              typename I,
              typename J,
              typename C>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void sddmm_csx_sample_kernel(J M,
                                 J N,
                                 I nnz,
                                 const C* __restrict__ dense_C,
                                 int64_t lda,
                                 C* __restrict__ csx_val,
                                 const I* __restrict__ csx_ptr,
                                 const J* __restrict__ csx_ind,
                                 rocsparse_index_base csx_base)
    {
        static_assert(NTHREADS_PER_GROUP > 0
                          && (NTHREADS_PER_GROUP & (NTHREADS_PER_GROUP - 1)) == 0,
                      "NTHREADS_PER_GROUP must be a power of two.");
        static_assert(BLOCKSIZE > 0, "BLOCKSIZE must be positive.");
        static_assert(BLOCKSIZE % NTHREADS_PER_GROUP == 0,
                      "BLOCKSIZE must be a multiple of NTHREADS_PER_GROUP.");

        static constexpr int64_t GROUPS_PER_BLOCK
            = static_cast<int64_t>(BLOCKSIZE / NTHREADS_PER_GROUP);

        const auto lid = hipThreadIdx_x & (NTHREADS_PER_GROUP - 1);
        const auto wid = hipThreadIdx_x / NTHREADS_PER_GROUP;

        static constexpr bool row_oriented = (DIRECTION == rocsparse_direction_row);

        // Same clamp/stride contract as the main kernel above: grid.x is sized by
        // rocsparse::get_grid_size_x and therefore capped at the device limit, so
        // the block walks its group base forward by hipGridDim_x * GROUPS_PER_BLOCK
        // until every row (CSR) or column (CSC) is sampled. The base and the stride
        // involve only hipBlockIdx_x, hipGridDim_x, the M/N arguments and compile
        // time constants, so the trip count is block uniform; the per-thread group
        // index is added inside the body.
        const int64_t bound   = static_cast<int64_t>((row_oriented) ? M : N);
        const int64_t stride  = static_cast<int64_t>(hipGridDim_x) * GROUPS_PER_BLOCK;
        const int64_t initial = static_cast<int64_t>(hipBlockIdx_x) * GROUPS_PER_BLOCK;

        for(int64_t base = initial; base < bound; base += stride)
        {
            const int64_t gwid64 = base + static_cast<int64_t>(wid);
            if(gwid64 >= bound)
            {
                continue;
            }
            const J gwid = static_cast<J>(gwid64);

            const I start = csx_ptr[gwid] - csx_base;
            const I end   = csx_ptr[gwid + 1] - csx_base;

            for(I at = start + lid; at < end; at += NTHREADS_PER_GROUP)
            {
                const I ind = csx_ind[at] - csx_base;

                const J row = (row_oriented) ? gwid : ind;
                const J col = (row_oriented) ? ind : gwid;

                csx_val[at] = dense_C[col * lda + row];
            }
        }
    }
}
