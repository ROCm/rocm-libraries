/************************************************************************
 * Derived from the BSD3-licensed
 * LAPACK routine (version 3.12.0) --
 *     Univ. of Tennessee, Univ. of California Berkeley,
 *     Univ. of Colorado Denver and NAG Ltd..
 *     November 2023
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

#pragma once

#include "ideal_sizes.hpp"
#include "lib_device_helpers.hpp"
#include "rocblas.hpp"
#include "rocsolver/rocsolver.h"
#include "rocsolver_run_specialized_kernels.hpp"
#include "rocsolver_workspace_helper.hpp"

ROCSOLVER_BEGIN_NAMESPACE

/** Sets info[bid] to the position (1-based) of the first zero diagonal element of A_bid, or to
    zero if there is none (min-reduction in shared memory of BS1 entries of type I).
    Grid (1, 1, batch_count), block BS1. (check_singularity has 32-bit sizes and info.) **/
template <typename T, typename I, typename U>
ROCSOLVER_KERNEL void __launch_bounds__(BS1) trtrs_check_singularity(const I n,
                                                                     U A,
                                                                     const rocblas_stride shiftA,
                                                                     const I lda,
                                                                     const rocblas_stride strideA,
                                                                     I* info)
{
    const I bid = blockIdx.z;
    const I tid = threadIdx.x;

    // (2 KB for BS1 = 256 and I = int64_t)
    __shared__ I sfirst[BS1];

    const T* a = load_ptr_batch<T>(A, bid, shiftA, strideA);

    // first zero diagonal element seen by this thread (n if none)
    I first = n;
    for(I i = tid; i < n; i += BS1)
    {
        if(a[idx2D(i, i, lda)] == T(0))
        {
            first = i;
            break;
        }
    }

    sfirst[tid] = first;
    __syncthreads(); // all entries must be set before the reduction reads them
    for(I k = BS1 / 2; k > 0; k /= 2)
    {
        if(tid < k)
            sfirst[tid] = std::min(sfirst[tid], sfirst[tid + k]);
        __syncthreads(); // the next step reads the entries updated in this one
    }

    if(tid == 0)
        info[bid] = (sfirst[0] < n) ? sfirst[0] + 1 : 0;
}

/** Copies B_bid to the buffer (TO_BUFFER) or back, for the instances with info[bid] != 0, so
    that their B_bid is not modified. Grid (nbx, nby, batch_count) with nbx <= ceil(n / BS2) and
    nby <= ceil(nrhs / BS2), block (BS2, BS2); grid-stride loops over the rows and the columns. (copy_mat has
    32-bit sizes, and one thread for each element.) **/
template <bool TO_BUFFER, typename T, typename I, typename U>
ROCSOLVER_KERNEL void trtrs_save_rhs(const I n,
                                     const I nrhs,
                                     U B,
                                     const rocblas_stride shiftB,
                                     const I ldb,
                                     const rocblas_stride strideB,
                                     T* buffer,
                                     const I* info)
{
    const I bid = blockIdx.z;
    if(info[bid] == 0)
        return;

    const int64_t i_start = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    const int64_t i_inc = gridDim.x * int64_t(blockDim.x);
    const int64_t j_start = blockIdx.y * int64_t(blockDim.y) + threadIdx.y;
    const int64_t j_inc = gridDim.y * int64_t(blockDim.y);

    T* bb = load_ptr_batch<T>(B, bid, shiftB, strideB);
    T* buf = buffer + rocblas_stride(bid) * n * nrhs;

    for(int64_t j = j_start; j < nrhs; j += j_inc)
    {
        for(int64_t i = i_start; i < n; i += i_inc)
        {
            if constexpr(TO_BUFFER)
                buf[i + j * n] = bb[i + j * ldb];
            else
                bb[i + j * ldb] = buf[i + j * n];
        }
    }
}

template <typename T, typename I>
rocblas_status rocsolver_trtrs_argCheck(rocblas_handle handle,
                                        const rocblas_fill uplo,
                                        const rocblas_operation trans,
                                        const rocblas_diagonal diag,
                                        const I n,
                                        const I nrhs,
                                        const I lda,
                                        const I ldb,
                                        T A,
                                        T B,
                                        I* info,
                                        const I batch_count = 1)
{
    // order is important for unit tests:

    // 1. invalid/non-supported values
    if(uplo != rocblas_fill_upper && uplo != rocblas_fill_lower)
        return rocblas_status_invalid_value;
    if(trans != rocblas_operation_none && trans != rocblas_operation_transpose
       && trans != rocblas_operation_conjugate_transpose)
        return rocblas_status_invalid_value;
    if(diag != rocblas_diagonal_non_unit && diag != rocblas_diagonal_unit)
        return rocblas_status_invalid_value;

    // 2. invalid size
    if(n < 0 || nrhs < 0 || lda < n || ldb < n || batch_count < 0)
        return rocblas_status_invalid_size;

    // skip pointer check if querying memory size
    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_status_continue;

    // 3. invalid pointers
    if((n && batch_count && !A) || (n && nrhs && batch_count && !B) || (batch_count && !info))
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

template <bool BATCHED, bool STRIDED, typename T, typename I>
void rocsolver_trtrs_getMemorySize(const rocblas_operation trans,
                                   const rocblas_diagonal diag,
                                   const I n,
                                   const I nrhs,
                                   const I lda,
                                   const I ldb,
                                   const I batch_count,
                                   rocsolver_workspace_helper* work_helper)
{
    // if quick return, no workspace is needed
    if(n == 0 || nrhs == 0 || batch_count == 0)
        return;

    // workspace required for calling TRSM
    bool optim_mem;
    size_t size_work1, size_work2, size_work3, size_work4;
    rocsolver_trsm_mem<BATCHED, STRIDED, T>(rocblas_side_left, trans, n, nrhs, batch_count,
                                            &size_work1, &size_work2, &size_work3, &size_work4,
                                            &optim_mem, false, lda, ldb);

    // copy of B, restored for the singular instances (only if A can be singular)
    const size_t size_workB
        = (diag == rocblas_diagonal_non_unit) ? sizeof(T) * n * nrhs * batch_count : 0;

    work_helper->set_trsm_optim_mem(optim_mem);
    work_helper->assign_sizes({{"work1", size_work1},
                               {"work2", size_work2},
                               {"work3", size_work3},
                               {"work4", size_work4},
                               {"workB", size_workB}});
}

/** TRTRS solves op(A_l) * X_l = B_l with the triangular matrices A_l, for l = 0, ..., batch_count - 1.

    On input, B holds the right-hand sides. On output, B_l is overwritten by X_l if info[l] = 0. If
    info[l] = i > 0, the i-th diagonal element of A_l is zero (it is the first one) and B_l is not
    modified. batch_count must be at most MAX_BATCH_COUNT. **/
template <bool BATCHED, bool STRIDED, typename T, typename I, typename U>
rocblas_status rocsolver_trtrs_template(rocblas_handle handle,
                                        const rocblas_fill uplo,
                                        const rocblas_operation trans,
                                        const rocblas_diagonal diag,
                                        const I n,
                                        const I nrhs,
                                        U A,
                                        const rocblas_stride shiftA,
                                        const I lda,
                                        const rocblas_stride strideA,
                                        U B,
                                        const rocblas_stride shiftB,
                                        const I ldb,
                                        const rocblas_stride strideB,
                                        I* info,
                                        const I batch_count,
                                        rocsolver_workspace_helper* work_helper)
{
    ROCSOLVER_ENTER("trtrs", "uplo:", uplo, "trans:", trans, "diag:", diag, "n:", n, "nrhs:", nrhs,
                    "shiftA:", shiftA, "lda:", lda, "shiftB:", shiftB, "ldb:", ldb,
                    "bc:", batch_count);

    // quick return
    if(batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    // info = 0
    const I blocksReset = ceildiv(batch_count, I(BS1));
    ROCSOLVER_LAUNCH_KERNEL((reset_info<I, I, I>), dim3(blocksReset), dim3(BS1), 0, stream, info,
                            batch_count, I(0));

    // quick return
    if(n == 0)
        return rocblas_status_success;

    // as in LAPACK, check for singularity even if there is no right hand side
    const bool check = (diag == rocblas_diagonal_non_unit);
    if(check)
        ROCSOLVER_LAUNCH_KERNEL((trtrs_check_singularity<T>), dim3(1, 1, batch_count), dim3(BS1), 0,
                                stream, n, A, shiftA, lda, strideA, info);

    // quick return
    if(nrhs == 0)
        return rocblas_status_success;

    // everything must be executed with scalars on the host
    rocblas_pointer_mode_saver saver(handle, rocblas_pointer_mode_host);

    // prepare workspace
    const bool optim_mem = work_helper->get_trsm_optim_mem();
    void* work1 = work_helper->at<void>("work1");
    void* work2 = work_helper->at<void>("work2");
    void* work3 = work_helper->at<void>("work3");
    void* work4 = work_helper->at<void>("work4");
    T* workB = work_helper->at<T>("workB");

    // (a launch has at most INT32_MAX threads and 64K - 1 blocks in y and z: the kernel loops over
    // the rest of the rows and of the columns. As batch_count <= MAX_BATCH_COUNT, there is at
    // least one block for each matrix)
    static constexpr int64_t max_blocks = INT32_MAX / (BS2 * BS2);
    static constexpr int64_t max_blocksy = 64 * 1024 - 1;
    const int64_t blocksx = std::min<int64_t>(ceildiv(n, BS2), max_blocks / batch_count);
    const int64_t blocksy
        = std::min<int64_t>({ceildiv(nrhs, BS2), max_blocks / (batch_count * blocksx), max_blocksy});
    const dim3 gridCopy(blocksx, blocksy, batch_count);
    const dim3 threadsCopy(BS2, BS2, 1);

    // save B for the singular instances
    if(check)
        ROCSOLVER_LAUNCH_KERNEL((trtrs_save_rhs<true, T>), gridCopy, threadsCopy, 0, stream, n,
                                nrhs, B, shiftB, ldb, strideB, workB, info);

    // solve op(A) X = B, overwriting B with X
    if(uplo == rocblas_fill_upper)
    {
        ROCBLAS_CHECK(rocsolver_trsm_upper<BATCHED, STRIDED, T>(
            handle, rocblas_side_left, trans, diag, n, nrhs, A, shiftA, lda, strideA, B, shiftB,
            ldb, strideB, batch_count, optim_mem, work1, work2, work3, work4));
    }
    else
    {
        ROCBLAS_CHECK(rocsolver_trsm_lower<BATCHED, STRIDED, T>(
            handle, rocblas_side_left, trans, diag, n, nrhs, A, shiftA, lda, strideA, B, shiftB,
            ldb, strideB, batch_count, optim_mem, work1, work2, work3, work4));
    }

    // restore B for the singular instances
    if(check)
        ROCSOLVER_LAUNCH_KERNEL((trtrs_save_rhs<false, T>), gridCopy, threadsCopy, 0, stream, n,
                                nrhs, B, shiftB, ldb, strideB, workB, info);

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
