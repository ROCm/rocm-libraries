/* **************************************************************************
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
 * *************************************************************************/

#include "exceptions.hpp"
#include "roclapack_sygvdj_hegvdj.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename S, typename U>
rocblas_status rocsolver_sygvdj_hegvdj_strided_batched_impl(rocblas_handle handle,
                                                            const rocblas_eform itype,
                                                            const rocblas_evect evect,
                                                            const rocblas_fill uplo,
                                                            const rocblas_int n,
                                                            U A_arg,
                                                            const rocblas_int lda,
                                                            const rocblas_stride strideA,
                                                            U B_arg,
                                                            const rocblas_int ldb,
                                                            const rocblas_stride strideB,
                                                            S* D_arg,
                                                            const rocblas_stride strideD,
                                                            rocblas_int* info_arg,
                                                            const rocblas_int batch_count_arg)
try
{
    const char* name = (!rocblas_is_complex<T> ? "sygvdj_strided_batched" : "hegvdj_strided_batched");
    ROCSOLVER_ENTER_TOP(name, "--itype", itype, "--evect", evect, "--uplo", uplo, "-n", n, "--lda",
                        lda, "--strideA", strideA, "--ldb", ldb, "--strideB", strideB, "--strideD",
                        strideD, "--batch_count", batch_count_arg);

    {
        auto const A = A_arg;
        auto const B = B_arg;
        auto const D = D_arg;
        auto const info = info_arg;
        auto const batch_count = batch_count_arg;

        if(!handle)
            return rocblas_status_invalid_handle;

        // argument checking
        rocblas_status st = rocsolver_sygvdj_hegvdj_argCheck(handle, itype, evect, uplo, n, lda,
                                                             ldb, A, B, D, info, batch_count);
        if(st != rocblas_status_continue)
            return st;
    }

    // working with unshifted arrays
    rocblas_stride shiftA = 0;
    rocblas_stride shiftB = 0;

    // break up large batch_count into multiple invocations, each with
    // batch_count no larger than max_batch_count
    rocblas_int const max_batch_count = 64 * 1024 - 1;
    rocblas_int const nsweep = ceildiv(batch_count_arg, MAX_BATCH_COUNT);
    rocblas_int const bid_inc = (nsweep == 0) ? 0 : ceildiv(batch_count_arg, nsweep);

    // memory workspace sizes:
    // size for constants in rocblas calls
    size_t size_scalars;
    // size of reusable workspaces
    bool optim_mem;
    size_t size_work1, size_work2, size_work3, size_work4;
    // extra requirements for calling SYEVDJ/HEEVDJ
    size_t size_workE;
    size_t size_workTau;
    size_t size_workVec;
    size_t size_workSplits;
    size_t size_workArr;
    // size of temporary info array
    size_t size_iinfo;

    {
        rocblas_int const batch_count = bid_inc;
        rocsolver_sygvdj_hegvdj_getMemorySize<false, true, T, S>(
            itype, evect, uplo, n, batch_count, &size_scalars, &size_work1, &size_work2,
            &size_work3, &size_work4, &size_workE, &size_workTau, &size_workVec, &size_workSplits,
            &size_iinfo, &size_workArr, &optim_mem);
    }

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_set_optimal_device_memory_size(
            handle, size_scalars, size_work1, size_work2, size_work3, size_work4, size_workE,
            size_workTau, size_workVec, size_workSplits, size_iinfo, size_workArr);

    {
        bool const has_work = (batch_count_arg >= 1);
        if(!has_work)
        {
            return (rocblas_status_success);
        }
    }
    // memory workspace allocation
    void *scalars, *work1, *work2, *work3, *work4, *workE, *workTau, *workVec, *workSplits,
        *workArr, *iinfo;
    rocblas_device_malloc mem(handle, size_scalars, size_work1, size_work2, size_work3, size_work4,
                              size_workE, size_workTau, size_workVec, size_workSplits, size_iinfo,
                              size_workArr);

    if(!mem)
        return rocblas_status_memory_error;

    scalars = mem[0];
    work1 = mem[1];
    work2 = mem[2];
    work3 = mem[3];
    work4 = mem[4];
    workE = mem[5];
    workTau = mem[6];
    workVec = mem[7];
    workSplits = mem[8];
    iinfo = mem[9];
    workArr = mem[10];
    if(size_scalars > 0)
        init_scalars(handle, (T*)scalars);

    for(rocblas_int isweep = 0; isweep < nsweep; isweep++)
    {
        rocblas_int const bid = isweep * bid_inc;
        rocblas_int const batch_count = std::min(batch_count_arg - bid, bid_inc);

        auto const A = (A_arg == nullptr) ? nullptr : A_arg + bid * strideA;
        auto const B = (B_arg == nullptr) ? nullptr : B_arg + bid * strideB;
        auto const D = (D_arg == nullptr) ? nullptr : D_arg + bid * strideD;
        auto const info = (info_arg == nullptr) ? nullptr : info_arg + bid;

        // execution
        rocblas_status const istat = rocsolver_sygvdj_hegvdj_template<false, true, T>(
            handle, itype, evect, uplo, n, A, shiftA, lda, strideA, B, shiftB, ldb, strideB, D,
            strideD, info, batch_count, (T*)scalars, work1, work2, work3, work4, (S*)workE,
            (T*)workTau, (T*)workVec, (rocblas_int*)workSplits, (rocblas_int*)iinfo, workArr,
            optim_mem);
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

rocblas_status rocsolver_ssygvdj_strided_batched(rocblas_handle handle,
                                                 const rocblas_eform itype,
                                                 const rocblas_evect evect,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 float* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 float* B,
                                                 const rocblas_int ldb,
                                                 const rocblas_stride strideB,
                                                 float* D,
                                                 const rocblas_stride strideD,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_sygvdj_hegvdj_strided_batched_impl<float>(
        handle, itype, evect, uplo, n, A, lda, strideA, B, ldb, strideB, D, strideD, info,
        batch_count);
}

rocblas_status rocsolver_dsygvdj_strided_batched(rocblas_handle handle,
                                                 const rocblas_eform itype,
                                                 const rocblas_evect evect,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 double* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 double* B,
                                                 const rocblas_int ldb,
                                                 const rocblas_stride strideB,
                                                 double* D,
                                                 const rocblas_stride strideD,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_sygvdj_hegvdj_strided_batched_impl<double>(
        handle, itype, evect, uplo, n, A, lda, strideA, B, ldb, strideB, D, strideD, info,
        batch_count);
}

rocblas_status rocsolver_chegvdj_strided_batched(rocblas_handle handle,
                                                 const rocblas_eform itype,
                                                 const rocblas_evect evect,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 rocblas_float_complex* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 rocblas_float_complex* B,
                                                 const rocblas_int ldb,
                                                 const rocblas_stride strideB,
                                                 float* D,
                                                 const rocblas_stride strideD,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_sygvdj_hegvdj_strided_batched_impl<rocblas_float_complex>(
        handle, itype, evect, uplo, n, A, lda, strideA, B, ldb, strideB, D, strideD, info,
        batch_count);
}

rocblas_status rocsolver_zhegvdj_strided_batched(rocblas_handle handle,
                                                 const rocblas_eform itype,
                                                 const rocblas_evect evect,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 rocblas_double_complex* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 rocblas_double_complex* B,
                                                 const rocblas_int ldb,
                                                 const rocblas_stride strideB,
                                                 double* D,
                                                 const rocblas_stride strideD,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_sygvdj_hegvdj_strided_batched_impl<rocblas_double_complex>(
        handle, itype, evect, uplo, n, A, lda, strideA, B, ldb, strideB, D, strideD, info,
        batch_count);
}

} // extern C
