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

#include "rocauxiliary_orghr_unghr.hpp"
#include "exceptions.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename I>
rocblas_status rocsolver_orghr_unghr_impl(rocblas_handle handle,
                                          const I n,
                                          const I ilo,
                                          const I ihi,
                                          T* A,
                                          const I lda,
                                          T* tau)
try
{
    const char* name = (!rocblas_is_complex<T> ? "orghr" : "unghr");
    ROCSOLVER_ENTER_TOP(name, "-n", n, "--ilo", ilo, "--ihi", ihi, "--lda", lda);

    if(!handle)
        return rocblas_status_invalid_handle;

    // argument checking
    rocblas_status st = rocsolver_orghr_argCheck(handle, n, ilo, ihi, lda, A, tau);
    if(st != rocblas_status_continue)
        return st;

    // working with unshifted arrays
    rocblas_stride shiftA = 0;

    // normal (non-batched non-strided) execution
    rocblas_stride strideA = 0;
    rocblas_stride strideP = 0;
    I batch_count = 1;

    // memory workspace sizes:
    rocsolver_workspace_helper work_helper;
    rocsolver_orghr_unghr_getMemorySize<false, T>(n, ilo, ihi, batch_count, &work_helper);

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_set_optimal_device_memory_size(handle, work_helper.get_total_size<T>());

    // memory workspace allocation
    rocblas_device_malloc mem(handle, work_helper.get_total_size<T>());
    if(!mem)
        return rocblas_status_memory_error;

    ROCBLAS_CHECK(work_helper.assign_buffer<T>(handle, mem[0]));

    // execution
    return rocsolver_orghr_unghr_template<false, false, T>(
        handle, n, ilo, ihi, A, shiftA, lda, strideA, tau, strideP, batch_count, &work_helper);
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

rocblas_status rocsolver_sorghr(rocblas_handle handle,
                                const rocblas_int n,
                                const rocblas_int ilo,
                                const rocblas_int ihi,
                                float* A,
                                const rocblas_int lda,
                                float* tau)
{
#if defined(ROCSOLVER_ENABLE_XXGHR)
    return rocsolver::rocsolver_orghr_unghr_impl<float>(handle, n, ilo, ihi, A, lda, tau);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_dorghr(rocblas_handle handle,
                                const rocblas_int n,
                                const rocblas_int ilo,
                                const rocblas_int ihi,
                                double* A,
                                const rocblas_int lda,
                                double* tau)
{
#if defined(ROCSOLVER_ENABLE_XXGHR)
    return rocsolver::rocsolver_orghr_unghr_impl<double>(handle, n, ilo, ihi, A, lda, tau);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_cunghr(rocblas_handle handle,
                                const rocblas_int n,
                                const rocblas_int ilo,
                                const rocblas_int ihi,
                                rocblas_float_complex* A,
                                const rocblas_int lda,
                                rocblas_float_complex* tau)
{
#if defined(ROCSOLVER_ENABLE_XXGHR)
    return rocsolver::rocsolver_orghr_unghr_impl<rocblas_float_complex>(handle, n, ilo, ihi, A, lda,
                                                                        tau);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_zunghr(rocblas_handle handle,
                                const rocblas_int n,
                                const rocblas_int ilo,
                                const rocblas_int ihi,
                                rocblas_double_complex* A,
                                const rocblas_int lda,
                                rocblas_double_complex* tau)
{
#if defined(ROCSOLVER_ENABLE_XXGHR)
    return rocsolver::rocsolver_orghr_unghr_impl<rocblas_double_complex>(handle, n, ilo, ihi, A,
                                                                         lda, tau);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_sorghr_64(rocblas_handle handle,
                                   const int64_t n,
                                   const int64_t ilo,
                                   const int64_t ihi,
                                   float* A,
                                   const int64_t lda,
                                   float* tau)
{
#if defined(ROCSOLVER_ENABLE_XXGHR) && defined(HAVE_ROCBLAS_64)
    return rocsolver::rocsolver_orghr_unghr_impl<float>(handle, n, ilo, ihi, A, lda, tau);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_dorghr_64(rocblas_handle handle,
                                   const int64_t n,
                                   const int64_t ilo,
                                   const int64_t ihi,
                                   double* A,
                                   const int64_t lda,
                                   double* tau)
{
#if defined(ROCSOLVER_ENABLE_XXGHR) && defined(HAVE_ROCBLAS_64)
    return rocsolver::rocsolver_orghr_unghr_impl<double>(handle, n, ilo, ihi, A, lda, tau);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_cunghr_64(rocblas_handle handle,
                                   const int64_t n,
                                   const int64_t ilo,
                                   const int64_t ihi,
                                   rocblas_float_complex* A,
                                   const int64_t lda,
                                   rocblas_float_complex* tau)
{
#if defined(ROCSOLVER_ENABLE_XXGHR) && defined(HAVE_ROCBLAS_64)
    return rocsolver::rocsolver_orghr_unghr_impl<rocblas_float_complex>(handle, n, ilo, ihi, A, lda,
                                                                        tau);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_zunghr_64(rocblas_handle handle,
                                   const int64_t n,
                                   const int64_t ilo,
                                   const int64_t ihi,
                                   rocblas_double_complex* A,
                                   const int64_t lda,
                                   rocblas_double_complex* tau)
{
#if defined(ROCSOLVER_ENABLE_XXGHR) && defined(HAVE_ROCBLAS_64)
    return rocsolver::rocsolver_orghr_unghr_impl<rocblas_double_complex>(handle, n, ilo, ihi, A,
                                                                         lda, tau);
#else
    return rocblas_status_not_implemented;
#endif
}

} // extern C
