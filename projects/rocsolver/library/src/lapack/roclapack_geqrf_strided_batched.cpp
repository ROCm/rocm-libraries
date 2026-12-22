/* **************************************************************************
 * Copyright (C) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include "roclapack_geqrf.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename I, typename U>
rocblas_status rocsolver_geqrf_strided_batched_impl(rocblas_handle handle,
                                                    const I m,
                                                    const I n,
                                                    U A_arg,
                                                    const I lda,
                                                    const rocblas_stride strideA,
                                                    T* ipiv_arg,
                                                    const rocblas_stride stridep,
                                                    const I batch_count_arg)
try
{
    ROCSOLVER_ENTER_TOP("geqrf_strided_batched", "-m", m, "-n", n, "--lda", lda, "--strideA",
                        strideA, "--strideP", stridep, "--batch_count", batch_count_arg);

    if(!handle)
        return rocblas_status_invalid_handle;
    {
        auto const A = A_arg;
        auto const ipiv = ipiv_arg;
        auto const batch_count = batch_count_arg;

        // argument checking
        rocblas_status st = rocsolver_geqr2_geqrf_argCheck(handle, m, n, lda, A, ipiv, batch_count);
        if(st != rocblas_status_continue)
            return st;
    }

    // working with unshifted arrays
    rocblas_stride shiftA = 0;

    // memory workspace sizes:
    // size for constants in rocblas calls
    size_t size_scalars;
    // size of arrays of pointers (for batched cases) and re-usable workspace
    bool optim_mem;
    size_t size_work_workArr_work1, size_work2, size_work3, size_work4, size_workArr;
    // extra requirements for calling GEQR2 and to store temporary triangular factor
    size_t size_Abyx_norms_trfact;
    // extra requirements for calling GEQR2 and LARFB
    size_t size_diag_tmptr;

    I constexpr MEDIUM_BATCH_COUNT = (8 * 1024 );
    bool const is_small = (m <= GEQxF_GEQx2_SWITCHSIZE) ||
	                  (n <= GEQxF_GEQx2_SWITCHSIZE);
    I const max_batch_count = (!is_small) ? MEDIUM_BATCH_COUNT : MAX_BATCH_COUNT;
    I const nsweep = ceildiv(batch_count_arg, max_batch_count);
    I const bid_inc = (nsweep == 0) ? 0 : ceildiv(batch_count_arg, nsweep);

    {
        auto const batch_count = bid_inc;
        rocsolver_geqrf_getMemorySize<false, true, T>(
            m, n, batch_count, &size_scalars, &size_work_workArr_work1, &size_work2, &size_work3,
            &size_work4, &size_Abyx_norms_trfact, &size_diag_tmptr, &size_workArr, &optim_mem);
    }

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_set_optimal_device_memory_size(
            handle, size_scalars, size_work_workArr_work1, size_work2, size_work3, size_work4,
            size_Abyx_norms_trfact, size_diag_tmptr, size_workArr);

    {
        bool const has_work = (batch_count_arg >= 1);
        if(!has_work)
        {
            return (rocblas_status_success);
        }
    }
    // memory workspace allocation
    void *scalars, *work_workArr_work1, *work2, *work3, *work4, *Abyx_norms_trfact, *diag_tmptr,
        *workArr;
    rocblas_device_malloc mem(handle, size_scalars, size_work_workArr_work1, size_work2, size_work3,
                              size_work4, size_Abyx_norms_trfact, size_diag_tmptr, size_workArr);

    if(!mem)
        return rocblas_status_memory_error;

    scalars = mem[0];
    work_workArr_work1 = mem[1];
    work2 = mem[2];
    work3 = mem[3];
    work4 = mem[4];
    Abyx_norms_trfact = mem[5];
    diag_tmptr = mem[6];
    workArr = mem[7];
    if(size_scalars > 0)
        init_scalars(handle, (T*)scalars);

    for(I isweep = 0; isweep < nsweep; isweep++)
    {
        I const bid = isweep * bid_inc;
        I const batch_count = std::min(batch_count_arg - bid, bid_inc);

        auto const A = (A_arg == nullptr) ? nullptr : A_arg + bid * strideA;
        auto const ipiv = (ipiv_arg == nullptr) ? nullptr : ipiv_arg + bid * stridep;

        // execution
        ROCBLAS_CHECK(rocsolver_geqrf_template<false, true, T>(
            handle, m, n, A, shiftA, lda, strideA, ipiv, stridep, batch_count, (T*)scalars,
            work_workArr_work1, work2, work3, work4, (T*)Abyx_norms_trfact, (T*)diag_tmptr,
            (T**)workArr, optim_mem));
    }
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

rocblas_status rocsolver_sgeqrf_strided_batched(rocblas_handle handle,
                                                const rocblas_int m,
                                                const rocblas_int n,
                                                float* A,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                float* ipiv,
                                                const rocblas_stride stridep,
                                                const rocblas_int batch_count)
{
    return rocsolver::rocsolver_geqrf_strided_batched_impl<float>(handle, m, n, A, lda, strideA,
                                                                  ipiv, stridep, batch_count);
}

rocblas_status rocsolver_dgeqrf_strided_batched(rocblas_handle handle,
                                                const rocblas_int m,
                                                const rocblas_int n,
                                                double* A,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                double* ipiv,
                                                const rocblas_stride stridep,
                                                const rocblas_int batch_count)
{
    return rocsolver::rocsolver_geqrf_strided_batched_impl<double>(handle, m, n, A, lda, strideA,
                                                                   ipiv, stridep, batch_count);
}

rocblas_status rocsolver_cgeqrf_strided_batched(rocblas_handle handle,
                                                const rocblas_int m,
                                                const rocblas_int n,
                                                rocblas_float_complex* A,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                rocblas_float_complex* ipiv,
                                                const rocblas_stride stridep,
                                                const rocblas_int batch_count)
{
    return rocsolver::rocsolver_geqrf_strided_batched_impl<rocblas_float_complex>(
        handle, m, n, A, lda, strideA, ipiv, stridep, batch_count);
}

rocblas_status rocsolver_zgeqrf_strided_batched(rocblas_handle handle,
                                                const rocblas_int m,
                                                const rocblas_int n,
                                                rocblas_double_complex* A,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                rocblas_double_complex* ipiv,
                                                const rocblas_stride stridep,
                                                const rocblas_int batch_count)
{
    return rocsolver::rocsolver_geqrf_strided_batched_impl<rocblas_double_complex>(
        handle, m, n, A, lda, strideA, ipiv, stridep, batch_count);
}

rocblas_status rocsolver_sgeqrf_strided_batched_64(rocblas_handle handle,
                                                   const int64_t m,
                                                   const int64_t n,
                                                   float* A,
                                                   const int64_t lda,
                                                   const rocblas_stride strideA,
                                                   float* ipiv,
                                                   const rocblas_stride stridep,
                                                   const int64_t batch_count)
{
#ifdef HAVE_ROCBLAS_64
    return rocsolver::rocsolver_geqrf_strided_batched_impl<float>(handle, m, n, A, lda, strideA,
                                                                  ipiv, stridep, batch_count);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_dgeqrf_strided_batched_64(rocblas_handle handle,
                                                   const int64_t m,
                                                   const int64_t n,
                                                   double* A,
                                                   const int64_t lda,
                                                   const rocblas_stride strideA,
                                                   double* ipiv,
                                                   const rocblas_stride stridep,
                                                   const int64_t batch_count)
{
#ifdef HAVE_ROCBLAS_64
    return rocsolver::rocsolver_geqrf_strided_batched_impl<double>(handle, m, n, A, lda, strideA,
                                                                   ipiv, stridep, batch_count);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_cgeqrf_strided_batched_64(rocblas_handle handle,
                                                   const int64_t m,
                                                   const int64_t n,
                                                   rocblas_float_complex* A,
                                                   const int64_t lda,
                                                   const rocblas_stride strideA,
                                                   rocblas_float_complex* ipiv,
                                                   const rocblas_stride stridep,
                                                   const int64_t batch_count)
{
#ifdef HAVE_ROCBLAS_64
    return rocsolver::rocsolver_geqrf_strided_batched_impl<rocblas_float_complex>(
        handle, m, n, A, lda, strideA, ipiv, stridep, batch_count);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_zgeqrf_strided_batched_64(rocblas_handle handle,
                                                   const int64_t m,
                                                   const int64_t n,
                                                   rocblas_double_complex* A,
                                                   const int64_t lda,
                                                   const rocblas_stride strideA,
                                                   rocblas_double_complex* ipiv,
                                                   const rocblas_stride stridep,
                                                   const int64_t batch_count)
{
#ifdef HAVE_ROCBLAS_64
    return rocsolver::rocsolver_geqrf_strided_batched_impl<rocblas_double_complex>(
        handle, m, n, A, lda, strideA, ipiv, stridep, batch_count);
#else
    return rocblas_status_not_implemented;
#endif
}

} // extern C
