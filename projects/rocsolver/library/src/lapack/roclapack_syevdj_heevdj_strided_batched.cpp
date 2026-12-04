/* ************************************************************************
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * ************************************************************************ */

#include "exceptions.hpp"
#include "roclapack_syevdj_heevdj.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename S, typename W>
rocblas_status rocsolver_syevdj_heevdj_strided_batched_impl(rocblas_handle handle,
                                                            const rocblas_evect evect,
                                                            const rocblas_fill uplo,
                                                            const rocblas_int n,
                                                            W A_arg,
                                                            const rocblas_int lda,
                                                            const rocblas_stride strideA,
                                                            S* D_arg,
                                                            const rocblas_stride strideD,
                                                            rocblas_int* info_arg,
                                                            const rocblas_int batch_count_arg)
try
{
    const char* name = (!rocblas_is_complex<T> ? "syevdj_strided_batched" : "heevdj_strided_batched");
    ROCSOLVER_ENTER_TOP(name, "--evect", evect, "--uplo", uplo, "-n", n, "--lda", lda, "--strideA",
                        strideA, "--strideD", strideD, "--batch_count", batch_count_arg);

    {
        auto const A = A_arg;
        auto const D = D_arg;
        auto const info = info_arg;
        auto const batch_count = batch_count_arg;

        if(!handle)
            return rocblas_status_invalid_handle;

        // argument checking
        rocblas_status st
            = rocsolver_syevdj_heevdj_argCheck(handle, evect, uplo, n, A, lda, D, info, batch_count);
        if(st != rocblas_status_continue)
            return st;
    }

    // working with unshifted arrays
    rocblas_stride shiftA = 0;

    // strided_batched execution

    // break up large batch_count into multiple invocations, each with
    // batch_count no larger than max_batch_count
    rocblas_int const max_batch_count = 64 * 1024 - 1;
    rocblas_int const nsweep = ceildiv(batch_count_arg, MAX_BATCH_COUNT);
    rocblas_int const bid_inc = (nsweep == 0) ? 0 : ceildiv(batch_count_arg, nsweep);

    // memory workspace sizes:
    size_t size_scalars;
    size_t size_work1;
    size_t size_work2;
    size_t size_work3;
    size_t size_workSplits, size_work4;
    size_t size_workArr;
    size_t size_workTau;
    size_t size_workVec;
    size_t size_workE;

    {
        rocblas_int const batch_count = bid_inc;
        rocsolver_syevdj_heevdj_getMemorySize<false, T, S>(
            evect, uplo, n, batch_count, &size_scalars, &size_workE, &size_workTau, &size_workVec,
            &size_workSplits, &size_work1, &size_work2, &size_work3, &size_work4, &size_workArr);
    }

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_set_optimal_device_memory_size(
            handle, size_scalars, size_workE, size_workTau, size_workVec, size_workSplits,
            size_work1, size_work2, size_work3, size_work4, size_workArr);

    {
        bool const has_work = (batch_count_arg >= 1);
        if(!has_work)
        {
            return (rocblas_status_success);
        }
    }
    // memory workspace allocation
    void *scalars, *work1, *work2, *work3, *work4, *workE, *workVec, *workSplits, *workTau, *workArr;
    rocblas_device_malloc mem(handle, size_scalars, size_workE, size_workTau, size_workVec,
                              size_workSplits, size_work1, size_work2, size_work3, size_work4,
                              size_workArr);

    if(!mem)
        return rocblas_status_memory_error;

    scalars = mem[0];
    workE = mem[1];
    workTau = mem[2];
    workVec = mem[3];
    workSplits = mem[4];
    work1 = mem[5];
    work2 = mem[6];
    work3 = mem[7];
    work4 = mem[8];
    workArr = mem[9];
    if(size_scalars > 0)
        init_scalars(handle, (T*)scalars);

    for(rocblas_int isweep = 0; isweep < nsweep; isweep++)
    {
        rocblas_int const bid = isweep * bid_inc;
        rocblas_int const batch_count = std::min(batch_count_arg - bid, bid_inc);

        auto const A = (A_arg == nullptr) ? nullptr : A_arg + bid * strideA;
        auto const D = (D_arg == nullptr) ? nullptr : D_arg + bid * strideD;
        auto const info = (info_arg == nullptr) ? nullptr : info_arg + bid;

        rocblas_status const istat = rocsolver_syevdj_heevdj_template<false, true, T>(
            handle, evect, uplo, n, A, shiftA, lda, strideA, D, strideD, info, batch_count,
            (T*)scalars, (S*)workE, (T*)workTau, (T*)workVec, (rocblas_int*)workSplits, work1,
            work2, work3, work4, workArr);
        if(istat != rocblas_status_success)
        {
            return (istat);
        }
    } // end for isweep
    return (rocblas_status_success);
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

rocblas_status rocsolver_ssyevdj_strided_batched(rocblas_handle handle,
                                                 const rocblas_evect evect,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 float* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 float* D,
                                                 const rocblas_stride strideD,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_syevdj_heevdj_strided_batched_impl<float>(
        handle, evect, uplo, n, A, lda, strideA, D, strideD, info, batch_count);
}

rocblas_status rocsolver_dsyevdj_strided_batched(rocblas_handle handle,
                                                 const rocblas_evect evect,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 double* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 double* D,
                                                 const rocblas_stride strideD,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_syevdj_heevdj_strided_batched_impl<double>(
        handle, evect, uplo, n, A, lda, strideA, D, strideD, info, batch_count);
}

rocblas_status rocsolver_cheevdj_strided_batched(rocblas_handle handle,
                                                 const rocblas_evect evect,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 rocblas_float_complex* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 float* D,
                                                 const rocblas_stride strideD,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_syevdj_heevdj_strided_batched_impl<rocblas_float_complex>(
        handle, evect, uplo, n, A, lda, strideA, D, strideD, info, batch_count);
}

rocblas_status rocsolver_zheevdj_strided_batched(rocblas_handle handle,
                                                 const rocblas_evect evect,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 rocblas_double_complex* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 double* D,
                                                 const rocblas_stride strideD,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_syevdj_heevdj_strided_batched_impl<rocblas_double_complex>(
        handle, evect, uplo, n, A, lda, strideA, D, strideD, info, batch_count);
}

} // extern C
