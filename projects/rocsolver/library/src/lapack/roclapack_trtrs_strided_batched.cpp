/* **************************************************************************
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

#include "exceptions.hpp"
#include "roclapack_trtrs.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename I>
rocblas_status rocsolver_trtrs_strided_batched_impl(rocblas_handle handle,
                                                    const rocblas_fill uplo,
                                                    const rocblas_operation trans,
                                                    const rocblas_diagonal diag,
                                                    const I n,
                                                    const I nrhs,
                                                    T* A,
                                                    const I lda,
                                                    const rocblas_stride strideA,
                                                    T* B,
                                                    const I ldb,
                                                    const rocblas_stride strideB,
                                                    I* info,
                                                    const I batch_count_arg)
try
{
    ROCSOLVER_ENTER_TOP("trtrs_strided_batched", "--uplo", uplo, "--trans", trans, "--diag", diag,
                        "-n", n, "--nrhs", nrhs, "--lda", lda, "--strideA", strideA, "--ldb", ldb,
                        "--strideB", strideB, "--batch_count", batch_count_arg);

    if(!handle)
        return rocblas_status_invalid_handle;

    // argument checking
    rocblas_status st = rocsolver_trtrs_argCheck(handle, uplo, trans, diag, n, nrhs, lda, ldb, A, B,
                                                 info, batch_count_arg);
    if(st != rocblas_status_continue)
        return st;

    // working with unshifted arrays
    rocblas_stride shiftA = 0;
    rocblas_stride shiftB = 0;

    // split batch
    I const nsweep = ceildiv(batch_count_arg, MAX_BATCH_COUNT);
    I const batch_count_split = (nsweep == 0) ? 0 : ceildiv(batch_count_arg, nsweep);

    // memory workspace sizes:
    rocsolver_workspace_helper work_helper;
    rocsolver_trtrs_getMemorySize<false, true, T>(trans, diag, n, nrhs, lda, ldb, batch_count_split,
                                                  &work_helper);

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_set_optimal_device_memory_size(handle, work_helper.get_total_size<T>());

    // memory workspace allocation
    rocblas_device_malloc mem(handle, work_helper.get_total_size<T>());

    if(!mem)
        return rocblas_status_memory_error;

    ROCBLAS_CHECK(work_helper.assign_buffer<T>(handle, mem[0]));

    for(I isweep = 0; isweep < nsweep; isweep++)
    {
        I const bid = isweep * batch_count_split;
        I const batch_count = std::min(batch_count_arg - bid, batch_count_split);

        auto const A_sweep = (A == nullptr) ? nullptr : A + bid * strideA;
        auto const B_sweep = (B == nullptr) ? nullptr : B + bid * strideB;

        // execution
        ROCBLAS_CHECK(rocsolver_trtrs_template<false, true, T>(
            handle, uplo, trans, diag, n, nrhs, A_sweep, shiftA, lda, strideA, B_sweep, shiftB, ldb,
            strideB, info + bid, batch_count, &work_helper));
    }

    return rocblas_status_success;
}
catch(...)
{
    return exception2rocblas_status();
}

ROCSOLVER_END_NAMESPACE

/*
 * ===========================================================================
 *    C wrapper
 * ===========================================================================
 */

extern "C" {

rocblas_status rocsolver_strtrs_strided_batched(rocblas_handle handle,
                                                const rocblas_fill uplo,
                                                const rocblas_operation trans,
                                                const rocblas_diagonal diag,
                                                const rocblas_int n,
                                                const rocblas_int nrhs,
                                                float* A,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                float* B,
                                                const rocblas_int ldb,
                                                const rocblas_stride strideB,
                                                rocblas_int* info,
                                                const rocblas_int batch_count)
{
    return rocsolver::rocsolver_trtrs_strided_batched_impl<float>(
        handle, uplo, trans, diag, n, nrhs, A, lda, strideA, B, ldb, strideB, info, batch_count);
}

rocblas_status rocsolver_dtrtrs_strided_batched(rocblas_handle handle,
                                                const rocblas_fill uplo,
                                                const rocblas_operation trans,
                                                const rocblas_diagonal diag,
                                                const rocblas_int n,
                                                const rocblas_int nrhs,
                                                double* A,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                double* B,
                                                const rocblas_int ldb,
                                                const rocblas_stride strideB,
                                                rocblas_int* info,
                                                const rocblas_int batch_count)
{
    return rocsolver::rocsolver_trtrs_strided_batched_impl<double>(
        handle, uplo, trans, diag, n, nrhs, A, lda, strideA, B, ldb, strideB, info, batch_count);
}

rocblas_status rocsolver_ctrtrs_strided_batched(rocblas_handle handle,
                                                const rocblas_fill uplo,
                                                const rocblas_operation trans,
                                                const rocblas_diagonal diag,
                                                const rocblas_int n,
                                                const rocblas_int nrhs,
                                                rocblas_float_complex* A,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                rocblas_float_complex* B,
                                                const rocblas_int ldb,
                                                const rocblas_stride strideB,
                                                rocblas_int* info,
                                                const rocblas_int batch_count)
{
    return rocsolver::rocsolver_trtrs_strided_batched_impl<rocblas_float_complex>(
        handle, uplo, trans, diag, n, nrhs, A, lda, strideA, B, ldb, strideB, info, batch_count);
}

rocblas_status rocsolver_ztrtrs_strided_batched(rocblas_handle handle,
                                                const rocblas_fill uplo,
                                                const rocblas_operation trans,
                                                const rocblas_diagonal diag,
                                                const rocblas_int n,
                                                const rocblas_int nrhs,
                                                rocblas_double_complex* A,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                rocblas_double_complex* B,
                                                const rocblas_int ldb,
                                                const rocblas_stride strideB,
                                                rocblas_int* info,
                                                const rocblas_int batch_count)
{
    return rocsolver::rocsolver_trtrs_strided_batched_impl<rocblas_double_complex>(
        handle, uplo, trans, diag, n, nrhs, A, lda, strideA, B, ldb, strideB, info, batch_count);
}

rocblas_status rocsolver_strtrs_strided_batched_64(rocblas_handle handle,
                                                   const rocblas_fill uplo,
                                                   const rocblas_operation trans,
                                                   const rocblas_diagonal diag,
                                                   const int64_t n,
                                                   const int64_t nrhs,
                                                   float* A,
                                                   const int64_t lda,
                                                   const rocblas_stride strideA,
                                                   float* B,
                                                   const int64_t ldb,
                                                   const rocblas_stride strideB,
                                                   int64_t* info,
                                                   const int64_t batch_count)
{
#ifdef HAVE_ROCBLAS_64
    return rocsolver::rocsolver_trtrs_strided_batched_impl<float>(
        handle, uplo, trans, diag, n, nrhs, A, lda, strideA, B, ldb, strideB, info, batch_count);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_dtrtrs_strided_batched_64(rocblas_handle handle,
                                                   const rocblas_fill uplo,
                                                   const rocblas_operation trans,
                                                   const rocblas_diagonal diag,
                                                   const int64_t n,
                                                   const int64_t nrhs,
                                                   double* A,
                                                   const int64_t lda,
                                                   const rocblas_stride strideA,
                                                   double* B,
                                                   const int64_t ldb,
                                                   const rocblas_stride strideB,
                                                   int64_t* info,
                                                   const int64_t batch_count)
{
#ifdef HAVE_ROCBLAS_64
    return rocsolver::rocsolver_trtrs_strided_batched_impl<double>(
        handle, uplo, trans, diag, n, nrhs, A, lda, strideA, B, ldb, strideB, info, batch_count);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_ctrtrs_strided_batched_64(rocblas_handle handle,
                                                   const rocblas_fill uplo,
                                                   const rocblas_operation trans,
                                                   const rocblas_diagonal diag,
                                                   const int64_t n,
                                                   const int64_t nrhs,
                                                   rocblas_float_complex* A,
                                                   const int64_t lda,
                                                   const rocblas_stride strideA,
                                                   rocblas_float_complex* B,
                                                   const int64_t ldb,
                                                   const rocblas_stride strideB,
                                                   int64_t* info,
                                                   const int64_t batch_count)
{
#ifdef HAVE_ROCBLAS_64
    return rocsolver::rocsolver_trtrs_strided_batched_impl<rocblas_float_complex>(
        handle, uplo, trans, diag, n, nrhs, A, lda, strideA, B, ldb, strideB, info, batch_count);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_ztrtrs_strided_batched_64(rocblas_handle handle,
                                                   const rocblas_fill uplo,
                                                   const rocblas_operation trans,
                                                   const rocblas_diagonal diag,
                                                   const int64_t n,
                                                   const int64_t nrhs,
                                                   rocblas_double_complex* A,
                                                   const int64_t lda,
                                                   const rocblas_stride strideA,
                                                   rocblas_double_complex* B,
                                                   const int64_t ldb,
                                                   const rocblas_stride strideB,
                                                   int64_t* info,
                                                   const int64_t batch_count)
{
#ifdef HAVE_ROCBLAS_64
    return rocsolver::rocsolver_trtrs_strided_batched_impl<rocblas_double_complex>(
        handle, uplo, trans, diag, n, nrhs, A, lda, strideA, B, ldb, strideB, info, batch_count);
#else
    return rocblas_status_not_implemented;
#endif
}

} // extern C
