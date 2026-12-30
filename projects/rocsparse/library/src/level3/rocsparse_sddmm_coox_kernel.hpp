/* ************************************************************************
 * Copyright (C) 2021-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
    // bid is the coefficient block this thread block handles (hipBlockIdx_x, or
    // the grid-stride block index when grid.x was clamped against the device
    // limit). It is always 64-bit so bid * NUM_COEFF cannot wrap.
    template <rocsparse_int BLOCKSIZE,
              rocsparse_int NTHREADS_PER_DOTPRODUCT,
              bool          AOS,
              typename T,
              typename I,
              typename J,
              typename A,
              typename B,
              typename C>
    ROCSPARSE_DEVICE_ILF void sddmm_coox_device(int64_t             bid,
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
                                                C* __restrict__ coo_val,
                                                const I* __restrict__ coo_row_ind,
                                                const I* __restrict__ coo_col_ind,
                                                rocsparse_index_base coo_base)
    {
        //
        // Each group treats one row / column
        //
        static_assert(BLOCKSIZE > 0, "BLOCKSIZE must be positive.");
        static_assert(BLOCKSIZE % NTHREADS_PER_DOTPRODUCT == 0,
                      "BLOCKSIZE must be a multiple of NTHREADS_PER_DOTPRODUCT.");

        static constexpr rocsparse_int NUM_COEFF         = (BLOCKSIZE / NTHREADS_PER_DOTPRODUCT);
        const I                        local_coeff_index = hipThreadIdx_x / NTHREADS_PER_DOTPRODUCT;
        const I local_thread_index                       = hipThreadIdx_x % NTHREADS_PER_DOTPRODUCT;

        const int64_t incx = (orderA == rocsparse_order_column)
                                 ? ((transA == rocsparse_operation_none) ? lda : 1)
                                 : ((transA == rocsparse_operation_none) ? 1 : lda);

        const int64_t incy = (orderB == rocsparse_order_column)
                                 ? ((transB == rocsparse_operation_none) ? 1 : ldb)
                                 : ((transB == rocsparse_operation_none) ? ldb : 1);

        const int64_t innz = bid * NUM_COEFF + local_coeff_index;
        if(innz >= nnz)
        {
            return;
        }

        const I i = coo_row_ind[innz * ((AOS) ? 2 : 1)] - coo_base;
        const I j = coo_col_ind[innz * ((AOS) ? 2 : 1)] - coo_base;

        const A* x
            = (orderA == rocsparse_order_column)
                  ? ((transA == rocsparse_operation_none) ? (dense_A + i) : (dense_A + lda * i))
                  : ((transA == rocsparse_operation_none) ? (dense_A + lda * i) : (dense_A + i));

        const B* y
            = (orderB == rocsparse_order_column)
                  ? ((transB == rocsparse_operation_none) ? (dense_B + ldb * j) : (dense_B + j))
                  : ((transB == rocsparse_operation_none) ? (dense_B + j) : (dense_B + ldb * j));

        T sum = static_cast<T>(0);
        for(J k = local_thread_index; k < K; k += NTHREADS_PER_DOTPRODUCT)
        {
            sum = rocsparse::fma<T>(x[k * incx], y[k * incy], sum);
        }

        sum = rocsparse::wfreduce_sum<NTHREADS_PER_DOTPRODUCT>(sum);

        if(local_thread_index == NTHREADS_PER_DOTPRODUCT - 1)
        {
            if(alpha == static_cast<T>(0))
            {
                // As in BLAS, A and B do not contribute when alpha is zero.
                if(beta == static_cast<T>(0))
                {
                    coo_val[innz] = static_cast<T>(0);
                }
                else
                {
                    coo_val[innz] = rocsparse::fma<T>(beta, coo_val[innz], static_cast<T>(0));
                }
            }
            else if(beta == static_cast<T>(0))
            {
                coo_val[innz] = alpha * sum;
            }
            else
            {
                coo_val[innz] = rocsparse::fma<T>(beta, coo_val[innz], alpha * sum);
            }
        }
    }

    template <rocsparse_int BLOCKSIZE,
              rocsparse_int NTHREADS_PER_DOTPRODUCT,
              bool          AOS,
              bool          GRID_STRIDE,
              typename T,
              typename I,
              typename J,
              typename A,
              typename B,
              typename C>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void sddmm_coox_kernel(rocsparse_operation transA,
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
                           C* __restrict__ coo_val,
                           int64_t values_batch_stride_C,
                           const I* __restrict__ coo_row_ind,
                           int64_t row_indices_batch_stride_C,
                           const I* __restrict__ coo_col_ind,
                           int64_t              col_indices_batch_stride_C,
                           rocsparse_index_base coo_base,
                           bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha == static_cast<T>(0) && beta == static_cast<T>(1))
        {
            return;
        }

        // COO has a single per-batch stride (configured by the user via
        // rocsparse_coo_set_strided_batch) which applies to all three COO
        // buffers (row indices, column indices and values). The caller is
        // therefore required to lay out the three buffers with that same
        // stride, and to broadcast A or B across batches the caller passes
        // batch_stride_A == 0 or batch_stride_B == 0. For COO AoS the row and
        // column indices are interleaved in a single buffer (two index entries
        // per nonzero), so the row/column index strides are twice the value
        // stride; these strides are computed by the caller and passed in
        // separately here.
        //
        // The host launches GRID_STRIDE = false only when rocsparse::get_grid_size_x
        // did not clamp grid.x, so every coefficient block has its own thread block
        // and hipBlockIdx_x indexes it directly. When the clamp binds, GRID_STRIDE =
        // true walks the coefficient blocks in 64 bits with a block-uniform trip
        // count.
        static constexpr int64_t NUM_COEFF
            = static_cast<int64_t>(BLOCKSIZE / NTHREADS_PER_DOTPRODUCT);

        for(int64_t batch = hipBlockIdx_y; batch < batch_count; batch += hipGridDim_y)
        {
            const auto process_block = [&](int64_t bid) {
                rocsparse::sddmm_coox_device<BLOCKSIZE, NTHREADS_PER_DOTPRODUCT, AOS>(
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
                    load_pointer(coo_val, batch, values_batch_stride_C),
                    load_pointer(coo_row_ind, batch, row_indices_batch_stride_C),
                    load_pointer(coo_col_ind, batch, col_indices_batch_stride_C),
                    coo_base);
            };

            if constexpr(GRID_STRIDE)
            {
                for(int64_t bid = hipBlockIdx_x; bid * NUM_COEFF < nnz; bid += hipGridDim_x)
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

    template <rocsparse_int BLOCKSIZE, bool AOS, typename T, typename I, typename J, typename C>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void sddmm_coox_sample_kernel(J M,
                                  J N,
                                  I nnz,
                                  const C* __restrict__ dense_C,
                                  int64_t lda,
                                  C* __restrict__ coo_val,
                                  const I* __restrict__ coo_row,
                                  const I* __restrict__ coo_col,
                                  rocsparse_index_base coo_base)
    {
        const int64_t NUM_THREADS = static_cast<int64_t>(hipGridDim_x) * BLOCKSIZE;

        const int64_t gid = static_cast<int64_t>(hipBlockIdx_x) * BLOCKSIZE + hipThreadIdx_x;

        for(int64_t idx = gid; idx < nnz; idx += NUM_THREADS)
        {
            const I row = coo_row[idx * ((AOS) ? 2 : 1)] - coo_base;
            const I col = coo_col[idx * ((AOS) ? 2 : 1)] - coo_base;

            coo_val[idx] = dense_C[col * lda + row];
        }
    }
}
