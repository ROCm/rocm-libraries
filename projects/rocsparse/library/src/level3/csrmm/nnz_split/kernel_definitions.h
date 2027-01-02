/*! \file */
/* ************************************************************************
 * Copyright (C) 2025 Advanced Micro Devices, Inc. All rights Reserved.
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
#include "../../csrmm_device_nnz_split.h"
#include "../csrmm_common.h"
#include "rocsparse_scalar.hpp"

namespace rocsparse
{
    // The nnz split kernels below come in two variants, selected by GRID_STRIDE.
    // The host launches GRID_STRIDE = false only when rocsparse::get_grid_size_x
    // did not clamp grid.x, so every nnz block has its own block index and
    // hipBlockIdx_x is the block. GRID_STRIDE = true iterates over the full 64-bit
    // nnz block count when the clamp binds (AISPARSE-672).

    template <unsigned int BLOCKSIZE,
              unsigned int WF_SIZE,
              bool         GRID_STRIDE,
              typename I,
              typename J,
              typename A,
              typename B,
              typename C,
              typename T>
    __launch_bounds__(BLOCKSIZE) __global__
        void csrmmnn_nnz_split_main_kernel(bool    conj_A,
                                           bool    conj_B,
                                           J       ncol,
                                           J       m,
                                           J       n,
                                           J       k,
                                           I       nnz,
                                           int64_t batch_count,
                                           ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                           J* __restrict__ row_block_red,
                                           T* __restrict__ val_block_red,
                                           const J* __restrict__ row_limits,
                                           int64_t offsets_batch_stride_A,
                                           int64_t columns_values_batch_stride_A,
                                           const I* __restrict__ csr_row_ptr,
                                           const J* __restrict__ csr_col_ind,
                                           const A* __restrict__ csr_val,
                                           const B* __restrict__ dense_B,
                                           int64_t ldb,
                                           int64_t batch_stride_B,
                                           ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                           C* __restrict__ dense_C,
                                           int64_t              ldc,
                                           int64_t              batch_stride_C,
                                           rocsparse_order      order_C,
                                           rocsparse_index_base idx_base,
                                           bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);

        // nblocks is the logical nnz block count. The bound derives from the nnz
        // kernel argument and the compile-time BLOCKSIZE and the stride is
        // hipGridDim_x, so both are block uniform and the __syncthreads() calls in
        // the device function stay convergent.
        const int64_t nblocks = (static_cast<int64_t>(nnz) - 1) / BLOCKSIZE + 1;

        // Grid-stride loop over the batch dimension (grid y). Per-batch pointers
        // are computed with load_pointer so the device kernels stay batch-agnostic.
        // The reduction buffers are laid out contiguously per batch: row_block_red
        // has stride nblocks and val_block_red has stride nblocks * n, matching the
        // host allocation. These strides used to be read off hipGridDim_x, which is
        // only equal to nblocks while the grid is unclamped. row_limits is shared
        // across batches because every batch has the same sparsity pattern.
        for(int64_t batch = hipBlockIdx_y; batch < batch_count; batch += hipGridDim_y)
        {
            J* row_block_red_batch = load_pointer(row_block_red, batch, nblocks);

            const auto process_block = [&](auto bid) {
                if(alpha == 0)
                {
                    row_block_red_batch[bid] = -1;
                    return;
                }

                rocsparse::csrmmnn_nnz_split_main_device<BLOCKSIZE, WF_SIZE>(
                    conj_A,
                    conj_B,
                    bid,
                    nblocks,
                    ncol,
                    m,
                    n,
                    k,
                    nnz,
                    alpha,
                    row_block_red_batch,
                    load_pointer(val_block_red, batch, nblocks * n),
                    row_limits,
                    load_pointer(csr_row_ptr, batch, offsets_batch_stride_A),
                    load_pointer(csr_col_ind, batch, columns_values_batch_stride_A),
                    load_pointer(csr_val, batch, columns_values_batch_stride_A),
                    load_pointer(dense_B, batch, batch_stride_B),
                    ldb,
                    beta,
                    load_pointer(dense_C, batch, batch_stride_C),
                    ldc,
                    order_C,
                    idx_base);
            };

            if constexpr(GRID_STRIDE)
            {
                for(int64_t bid = hipBlockIdx_x; bid < nblocks; bid += hipGridDim_x)
                {
                    process_block(bid);

                    // The next iteration overwrites shared_row, which the end of this
                    // block's column loop reads.
                    __syncthreads();
                }
            }
            else
            {
                process_block(hipBlockIdx_x);
            }
        }
    }

    template <unsigned int BLOCKSIZE,
              unsigned int WF_SIZE,
              bool         GRID_STRIDE,
              typename I,
              typename J,
              typename A,
              typename B,
              typename C,
              typename T>
    __launch_bounds__(BLOCKSIZE) __global__
        void csrmmnn_nnz_split_remainder_kernel(bool    conj_A,
                                                bool    conj_B,
                                                J       offset,
                                                J       m,
                                                J       n,
                                                J       k,
                                                I       nnz,
                                                int64_t batch_count,
                                                ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                                J* __restrict__ row_block_red,
                                                T* __restrict__ val_block_red,
                                                const J* __restrict__ row_limits,
                                                int64_t offsets_batch_stride_A,
                                                int64_t columns_values_batch_stride_A,
                                                const I* __restrict__ csr_row_ptr,
                                                const J* __restrict__ csr_col_ind,
                                                const A* __restrict__ csr_val,
                                                const B* __restrict__ dense_B,
                                                int64_t ldb,
                                                int64_t batch_stride_B,
                                                ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                                C* __restrict__ dense_C,
                                                int64_t              ldc,
                                                int64_t              batch_stride_C,
                                                rocsparse_order      order_C,
                                                rocsparse_index_base idx_base,
                                                bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);

        // nnz blocks (grid x) and batches (grid y) as in the main kernel.
        const int64_t nblocks = (static_cast<int64_t>(nnz) - 1) / BLOCKSIZE + 1;

        for(int64_t batch = hipBlockIdx_y; batch < batch_count; batch += hipGridDim_y)
        {
            J* row_block_red_batch = load_pointer(row_block_red, batch, nblocks);

            const auto process_block = [&](auto bid) {
                if(alpha == 0)
                {
                    row_block_red_batch[bid] = -1;
                    return;
                }

                rocsparse::csrmmnn_nnz_split_remainder_device<BLOCKSIZE, WF_SIZE>(
                    conj_A,
                    conj_B,
                    bid,
                    nblocks,
                    offset,
                    m,
                    n,
                    k,
                    nnz,
                    alpha,
                    row_block_red_batch,
                    load_pointer(val_block_red, batch, nblocks * n),
                    row_limits,
                    load_pointer(csr_row_ptr, batch, offsets_batch_stride_A),
                    load_pointer(csr_col_ind, batch, columns_values_batch_stride_A),
                    load_pointer(csr_val, batch, columns_values_batch_stride_A),
                    load_pointer(dense_B, batch, batch_stride_B),
                    ldb,
                    beta,
                    load_pointer(dense_C, batch, batch_stride_C),
                    ldc,
                    order_C,
                    idx_base);
            };

            if constexpr(GRID_STRIDE)
            {
                // The device function starts with a barrier before it writes
                // shared_row, so consecutive iterations do not race.
                for(int64_t bid = hipBlockIdx_x; bid < nblocks; bid += hipGridDim_x)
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

    template <unsigned int BLOCKSIZE,
              unsigned int WF_SIZE,
              unsigned int LOOPS,
              bool         GRID_STRIDE,
              typename T,
              typename I,
              typename J,
              typename A,
              typename B,
              typename C>
    __launch_bounds__(BLOCKSIZE) __global__
        void csrmmnt_nnz_split_main_kernel(bool    conj_A,
                                           bool    conj_B,
                                           J       ncol,
                                           J       m,
                                           J       n,
                                           J       k,
                                           I       nnz,
                                           int64_t batch_count,
                                           ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                           const J* __restrict__ row_limits,
                                           int64_t offsets_batch_stride_A,
                                           int64_t columns_values_batch_stride_A,
                                           const I* __restrict__ csr_row_ptr,
                                           const J* __restrict__ csr_col_ind,
                                           const A* __restrict__ csr_val,
                                           const B* __restrict__ dense_B,
                                           int64_t ldb,
                                           int64_t batch_stride_B,
                                           C* __restrict__ dense_C,
                                           int64_t              ldc,
                                           int64_t              batch_stride_C,
                                           rocsparse_order      order_C,
                                           rocsparse_index_base idx_base,
                                           bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        if(alpha == 0)
        {
            return;
        }

        // One block per nnz block, the same count the nn path calls nblocks. The
        // bound derives from the nnz kernel argument and the compile-time BLOCKSIZE
        // and the stride is hipGridDim_x, so both are block uniform.
        const int64_t nblocks = (static_cast<int64_t>(nnz) - 1) / BLOCKSIZE + 1;

        // Grid-stride loop over the batch dimension (grid y). Per-batch pointers
        // are computed with load_pointer so the device kernels stay batch-agnostic.
        for(int64_t batch = hipBlockIdx_y; batch < batch_count; batch += hipGridDim_y)
        {
            const auto process_block = [&](auto bid) {
                rocsparse::csrmmnt_nnz_split_main_device<BLOCKSIZE, WF_SIZE, LOOPS>(
                    conj_A,
                    conj_B,
                    bid,
                    ncol,
                    m,
                    n,
                    k,
                    nnz,
                    alpha,
                    row_limits,
                    load_pointer(csr_row_ptr, batch, offsets_batch_stride_A),
                    load_pointer(csr_col_ind, batch, columns_values_batch_stride_A),
                    load_pointer(csr_val, batch, columns_values_batch_stride_A),
                    load_pointer(dense_B, batch, batch_stride_B),
                    ldb,
                    load_pointer(dense_C, batch, batch_stride_C),
                    ldc,
                    order_C,
                    idx_base);
            };

            if constexpr(GRID_STRIDE)
            {
                for(int64_t bid = hipBlockIdx_x; bid < nblocks; bid += hipGridDim_x)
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

    template <unsigned int BLOCKSIZE,
              unsigned int WF_SIZE,
              bool         GRID_STRIDE,
              typename T,
              typename I,
              typename J,
              typename A,
              typename B,
              typename C>
    __launch_bounds__(BLOCKSIZE) __global__
        void csrmmnt_nnz_split_remainder_kernel(bool    conj_A,
                                                bool    conj_B,
                                                J       offset,
                                                J       m,
                                                J       n,
                                                J       k,
                                                I       nnz,
                                                int64_t batch_count,
                                                ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                                const J* __restrict__ row_limits,
                                                int64_t offsets_batch_stride_A,
                                                int64_t columns_values_batch_stride_A,
                                                const I* __restrict__ csr_row_ptr,
                                                const J* __restrict__ csr_col_ind,
                                                const A* __restrict__ csr_val,
                                                const B* __restrict__ dense_B,
                                                int64_t ldb,
                                                int64_t batch_stride_B,
                                                C* __restrict__ dense_C,
                                                int64_t              ldc,
                                                int64_t              batch_stride_C,
                                                rocsparse_order      order_C,
                                                rocsparse_index_base idx_base,
                                                bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        if(alpha == 0)
        {
            return;
        }

        // nnz blocks (grid x) and batches (grid y) as in the main kernel.
        const int64_t nblocks = (static_cast<int64_t>(nnz) - 1) / BLOCKSIZE + 1;

        for(int64_t batch = hipBlockIdx_y; batch < batch_count; batch += hipGridDim_y)
        {
            const auto process_block = [&](auto bid) {
                rocsparse::csrmmnt_nnz_split_remainder_device<BLOCKSIZE, WF_SIZE>(
                    conj_A,
                    conj_B,
                    bid,
                    offset,
                    m,
                    n,
                    k,
                    nnz,
                    alpha,
                    row_limits,
                    load_pointer(csr_row_ptr, batch, offsets_batch_stride_A),
                    load_pointer(csr_col_ind, batch, columns_values_batch_stride_A),
                    load_pointer(csr_val, batch, columns_values_batch_stride_A),
                    load_pointer(dense_B, batch, batch_stride_B),
                    ldb,
                    load_pointer(dense_C, batch, batch_stride_C),
                    ldc,
                    order_C,
                    idx_base);
            };

            if constexpr(GRID_STRIDE)
            {
                for(int64_t bid = hipBlockIdx_x; bid < nblocks; bid += hipGridDim_x)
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
}

#define CSRMMNN_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, BLOCKSIZE, WFSIZE)       \
    CSRMMNN_NNZ_SPLIT_MAIN_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, false) \
    CSRMMNN_NNZ_SPLIT_MAIN_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, true)

#define CSRMMNN_NNZ_SPLIT_MAIN_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, GRID_STRIDE) \
    template __launch_bounds__(BLOCKSIZE) __global__ void                                  \
        rocsparse::csrmmnn_nnz_split_main_kernel<BLOCKSIZE, WFSIZE, GRID_STRIDE>(          \
            bool    conj_A,                                                                \
            bool    conj_B,                                                                \
            J       ncol,                                                                  \
            J       m,                                                                     \
            J       n,                                                                     \
            J       k,                                                                     \
            I       nnz,                                                                   \
            int64_t batch_count,                                                           \
            ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),                                 \
            J* __restrict__ row_block_red,                                                 \
            T* __restrict__ val_block_red,                                                 \
            const J* __restrict__ row_limits,                                              \
            int64_t offsets_batch_stride_A,                                                \
            int64_t columns_values_batch_stride_A,                                         \
            const I* __restrict__ csr_row_ptr,                                             \
            const J* __restrict__ csr_col_ind,                                             \
            const A* __restrict__ csr_val,                                                 \
            const B* __restrict__ dense_B,                                                 \
            int64_t ldb,                                                                   \
            int64_t batch_stride_B,                                                        \
            ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),                                  \
            C* __restrict__ dense_C,                                                       \
            int64_t              ldc,                                                      \
            int64_t              batch_stride_C,                                           \
            rocsparse_order      order_C,                                                  \
            rocsparse_index_base idx_base,                                                 \
            bool                 is_host_mode);

#define CSRMMNN_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, BLOCKSIZE, WFSIZE)       \
    CSRMMNN_NNZ_SPLIT_REMAINDER_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, false) \
    CSRMMNN_NNZ_SPLIT_REMAINDER_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, true)

#define CSRMMNN_NNZ_SPLIT_REMAINDER_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, GRID_STRIDE) \
    template __launch_bounds__(BLOCKSIZE) __global__ void                                       \
        rocsparse::csrmmnn_nnz_split_remainder_kernel<BLOCKSIZE, WFSIZE, GRID_STRIDE>(          \
            bool    conj_A,                                                                     \
            bool    conj_B,                                                                     \
            J       offset,                                                                     \
            J       m,                                                                          \
            J       n,                                                                          \
            J       k,                                                                          \
            I       nnz,                                                                        \
            int64_t batch_count,                                                                \
            ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),                                      \
            J* __restrict__ row_block_red,                                                      \
            T* __restrict__ val_block_red,                                                      \
            const J* __restrict__ row_limits,                                                   \
            int64_t offsets_batch_stride_A,                                                     \
            int64_t columns_values_batch_stride_A,                                              \
            const I* __restrict__ csr_row_ptr,                                                  \
            const J* __restrict__ csr_col_ind,                                                  \
            const A* __restrict__ csr_val,                                                      \
            const B* __restrict__ dense_B,                                                      \
            int64_t ldb,                                                                        \
            int64_t batch_stride_B,                                                             \
            ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),                                       \
            C* __restrict__ dense_C,                                                            \
            int64_t              ldc,                                                           \
            int64_t              batch_stride_C,                                                \
            rocsparse_order      order_C,                                                       \
            rocsparse_index_base idx_base,                                                      \
            bool                 is_host_mode);
#define CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, LOOPS)       \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, LOOPS, false) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, LOOPS, true)

#define CSRMMNT_NNZ_SPLIT_MAIN_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, LOOPS, GRID_STRIDE) \
    template __launch_bounds__(BLOCKSIZE) __global__ void                                         \
        rocsparse::csrmmnt_nnz_split_main_kernel<BLOCKSIZE, WFSIZE, LOOPS, GRID_STRIDE>(          \
            bool    conj_A,                                                                       \
            bool    conj_B,                                                                       \
            J       ncol,                                                                         \
            J       m,                                                                            \
            J       n,                                                                            \
            J       k,                                                                            \
            I       nnz,                                                                          \
            int64_t batch_count,                                                                  \
            ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),                                        \
            const J* __restrict__ row_limits,                                                     \
            int64_t offsets_batch_stride_A,                                                       \
            int64_t columns_values_batch_stride_A,                                                \
            const I* __restrict__ csr_row_ptr,                                                    \
            const J* __restrict__ csr_col_ind,                                                    \
            const A* __restrict__ csr_val,                                                        \
            const B* __restrict__ dense_B,                                                        \
            int64_t ldb,                                                                          \
            int64_t batch_stride_B,                                                               \
            C* __restrict__ dense_C,                                                              \
            int64_t              ldc,                                                             \
            int64_t              batch_stride_C,                                                  \
            rocsparse_order      order_C,                                                         \
            rocsparse_index_base idx_base,                                                        \
            bool                 is_host_mode);
#define CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, BLOCKSIZE, WFSIZE)       \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, false) \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, true)

#define CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL_GS(T, I, J, A, B, C, BLOCKSIZE, WFSIZE, GRID_STRIDE) \
    template __launch_bounds__(BLOCKSIZE) __global__ void                                       \
        rocsparse::csrmmnt_nnz_split_remainder_kernel<BLOCKSIZE, WFSIZE, GRID_STRIDE>(          \
            bool    conj_A,                                                                     \
            bool    conj_B,                                                                     \
            J       offset,                                                                     \
            J       m,                                                                          \
            J       n,                                                                          \
            J       k,                                                                          \
            I       nnz,                                                                        \
            int64_t batch_count,                                                                \
            ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),                                      \
            const J* __restrict__ row_limits,                                                   \
            int64_t offsets_batch_stride_A,                                                     \
            int64_t columns_values_batch_stride_A,                                              \
            const I* __restrict__ csr_row_ptr,                                                  \
            const J* __restrict__ csr_col_ind,                                                  \
            const A* __restrict__ csr_val,                                                      \
            const B* __restrict__ dense_B,                                                      \
            int64_t ldb,                                                                        \
            int64_t batch_stride_B,                                                             \
            C* __restrict__ dense_C,                                                            \
            int64_t              ldc,                                                           \
            int64_t              batch_stride_C,                                                \
            rocsparse_order      order_C,                                                       \
            rocsparse_index_base idx_base,                                                      \
            bool                 is_host_mode);
#define CSRMMNN_NNZ_SPLIT_MAIN_256_1(T, I, J, A, B, C) \
    CSRMMNN_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 1)
#define CSRMMNN_NNZ_SPLIT_MAIN_256_2(T, I, J, A, B, C) \
    CSRMMNN_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 2)
#define CSRMMNN_NNZ_SPLIT_MAIN_256_4(T, I, J, A, B, C) \
    CSRMMNN_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 4)
#define CSRMMNN_NNZ_SPLIT_MAIN_256_8(T, I, J, A, B, C) \
    CSRMMNN_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 8)

#define CSRMMNN_NNZ_SPLIT_REMAINDER_256_1(T, I, J, A, B, C) \
    CSRMMNN_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 1)
#define CSRMMNN_NNZ_SPLIT_REMAINDER_256_2(T, I, J, A, B, C) \
    CSRMMNN_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 2)
#define CSRMMNN_NNZ_SPLIT_REMAINDER_256_4(T, I, J, A, B, C) \
    CSRMMNN_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 4)
#define CSRMMNN_NNZ_SPLIT_REMAINDER_256_8(T, I, J, A, B, C) \
    CSRMMNN_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 8)

#define CSRMMNT_NNZ_SPLIT_MAIN_256_32_2(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 32, 2)
#define CSRMMNT_NNZ_SPLIT_MAIN_256_32_4(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 32, 4)
#define CSRMMNT_NNZ_SPLIT_MAIN_256_32_6(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 32, 6)
#define CSRMMNT_NNZ_SPLIT_MAIN_256_32_8(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 32, 8)
#define CSRMMNT_NNZ_SPLIT_MAIN_256_64_1(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 64, 1)
#define CSRMMNT_NNZ_SPLIT_MAIN_256_64_2(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 64, 2)
#define CSRMMNT_NNZ_SPLIT_MAIN_256_64_3(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 64, 3)
#define CSRMMNT_NNZ_SPLIT_MAIN_256_64_4(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_MAIN_KERNEL(T, I, J, A, B, C, 256, 64, 4)

#define CSRMMNT_NNZ_SPLIT_REMAINDER_256_1(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 1)
#define CSRMMNT_NNZ_SPLIT_REMAINDER_256_2(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 2)
#define CSRMMNT_NNZ_SPLIT_REMAINDER_256_4(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 4)
#define CSRMMNT_NNZ_SPLIT_REMAINDER_256_8(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 8)
#define CSRMMNT_NNZ_SPLIT_REMAINDER_256_16(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 16)
#define CSRMMNT_NNZ_SPLIT_REMAINDER_256_32(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 32)
#define CSRMMNT_NNZ_SPLIT_REMAINDER_256_64(T, I, J, A, B, C) \
    CSRMMNT_NNZ_SPLIT_REMAINDER_KERNEL(T, I, J, A, B, C, 256, 64)
