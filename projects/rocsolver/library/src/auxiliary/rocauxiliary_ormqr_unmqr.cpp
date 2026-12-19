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

#include "rocauxiliary_ormqr_unmqr.hpp"
#include "exceptions.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, bool COMPLEX = rocblas_is_complex<T>>
rocblas_status rocsolver_ormqr_unmqr_impl(rocblas_handle handle,
                                          const rocblas_side side,
                                          const rocblas_operation trans,
                                          const rocblas_int m,
                                          const rocblas_int n,
                                          const rocblas_int k,
                                          T* A,
                                          const rocblas_int lda,
                                          T* ipiv,
                                          T* C,
                                          const rocblas_int ldc)
try
{
    const char* name = (!rocblas_is_complex<T> ? "ormqr" : "unmqr");
    ROCSOLVER_ENTER_TOP(name, "--side", side, "--trans", trans, "-m", m, "-n", n, "-k", k, "--lda",
                        lda, "--ldc", ldc);

    if(!handle)
        return rocblas_status_invalid_handle;

    // argument checking
    rocblas_status st = rocsolver_orm2r_ormqr_argCheck<COMPLEX>(handle, side, trans, m, n, k, lda,
                                                                ldc, A, C, ipiv);
    if(st != rocblas_status_continue)
        return st;

    // working with unshifted arrays
    rocblas_int shiftA = 0;
    rocblas_int shiftC = 0;

    // normal (non-batched non-strided) execution
    rocblas_stride strideA = 0;
    rocblas_stride strideP = 0;
    rocblas_stride strideC = 0;
    rocblas_int batch_count = 1;

    // select algorithm variant
    rocsolver_alg_mode geqrf_mode;
    ROCBLAS_CHECK(rocsolver_get_alg_mode(handle, rocsolver_function_geqrf, &geqrf_mode));

    if(geqrf_mode == rocsolver_alg_mode_qr_trmm)
    {
        // traditional (trmm) path: larft + larfb -- LAPACK-compatible default
        size_t size_scalars;
        // extra requirements for calling ORM2R/UNM2R or LARFT + LARFB
        size_t size_AbyxORwork, size_diagORtmptr;
        // size of temporary array for triangular factor
        size_t size_trfact;
        // size of arrays of pointers (for batched cases)
        size_t size_workArr;
        rocsolver_ormqr_unmqr_getMemorySize<false, T>(side, m, n, k, batch_count, &size_scalars,
                                                      &size_AbyxORwork, &size_diagORtmptr, &size_trfact,
                                                      &size_workArr);

        if(rocblas_is_device_memory_size_query(handle))
            return rocblas_set_optimal_device_memory_size(handle, size_scalars, size_AbyxORwork,
                                                          size_diagORtmptr, size_trfact, size_workArr);

        // memory workspace allocation
        void *scalars, *AbyxORwork, *diagORtmptr, *trfact, *workArr;
        rocblas_device_malloc mem(handle, size_scalars, size_AbyxORwork, size_diagORtmptr, size_trfact,
                                  size_workArr);
        if(!mem)
            return rocblas_status_memory_error;

        scalars = mem[0];
        AbyxORwork = mem[1];
        diagORtmptr = mem[2];
        trfact = mem[3];
        workArr = mem[4];
        if(size_scalars > 0)
            init_scalars(handle, (T*)scalars);

        // execution
        return rocsolver_ormqr_unmqr_template<false, false, T>(
            handle, side, trans, m, n, k, A, shiftA, lda, strideA, ipiv, strideP, C, shiftC, ldc,
            strideC, batch_count, (T*)scalars, (T*)AbyxORwork, (T*)diagORtmptr, (T*)trfact, (T**)workArr);
    }
    else
    {
        // inverse (trsm) path: larft_inverse + larfb_inverse
        size_t size_scalars;
        bool optim_mem;
        size_t size_AbyxORwork, size_work2, size_work3, size_work4, size_diagORtmptr, size_trfact,
            size_workArr;
        rocsolver_ormqr_unmqr_getMemorySize<false, false, T>(
            side, trans, m, n, k, batch_count, &size_scalars, &size_AbyxORwork, &size_work2,
            &size_work3, &size_work4, &size_diagORtmptr, &size_trfact, &size_workArr, &optim_mem);

        if(rocblas_is_device_memory_size_query(handle))
            return rocblas_set_optimal_device_memory_size(
                handle, size_scalars, size_AbyxORwork, size_work2, size_work3, size_work4,
                size_diagORtmptr, size_trfact, size_workArr);

        // memory workspace allocation
        void *scalars, *AbyxORwork, *work2, *work3, *work4, *diagORtmptr, *trfact, *workArr;
        rocblas_device_malloc mem(handle, size_scalars, size_AbyxORwork, size_work2, size_work3,
                                  size_work4, size_diagORtmptr, size_trfact, size_workArr);
        if(!mem)
            return rocblas_status_memory_error;

        scalars = mem[0];
        AbyxORwork = mem[1];
        work2 = mem[2];
        work3 = mem[3];
        work4 = mem[4];
        diagORtmptr = mem[5];
        trfact = mem[6];
        workArr = mem[7];
        if(size_scalars > 0)
            init_scalars(handle, (T*)scalars);

        // execution
        return rocsolver_ormqr_unmqr_template<false, false, T>(
            handle, side, trans, m, n, k, A, shiftA, lda, strideA, ipiv, strideP, C, shiftC, ldc,
            strideC, batch_count, (T*)scalars, (T*)AbyxORwork, work2, work3, work4, (T*)diagORtmptr,
            (T*)trfact, (T**)workArr, optim_mem);
    }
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

rocblas_status rocsolver_sormqr(rocblas_handle handle,
                                const rocblas_side side,
                                const rocblas_operation trans,
                                const rocblas_int m,
                                const rocblas_int n,
                                const rocblas_int k,
                                float* A,
                                const rocblas_int lda,
                                float* ipiv,
                                float* C,
                                const rocblas_int ldc)
{
    return rocsolver::rocsolver_ormqr_unmqr_impl<float>(handle, side, trans, m, n, k, A, lda, ipiv,
                                                        C, ldc);
}

rocblas_status rocsolver_dormqr(rocblas_handle handle,
                                const rocblas_side side,
                                const rocblas_operation trans,
                                const rocblas_int m,
                                const rocblas_int n,
                                const rocblas_int k,
                                double* A,
                                const rocblas_int lda,
                                double* ipiv,
                                double* C,
                                const rocblas_int ldc)
{
    return rocsolver::rocsolver_ormqr_unmqr_impl<double>(handle, side, trans, m, n, k, A, lda, ipiv,
                                                         C, ldc);
}

rocblas_status rocsolver_cunmqr(rocblas_handle handle,
                                const rocblas_side side,
                                const rocblas_operation trans,
                                const rocblas_int m,
                                const rocblas_int n,
                                const rocblas_int k,
                                rocblas_float_complex* A,
                                const rocblas_int lda,
                                rocblas_float_complex* ipiv,
                                rocblas_float_complex* C,
                                const rocblas_int ldc)
{
    return rocsolver::rocsolver_ormqr_unmqr_impl<rocblas_float_complex>(handle, side, trans, m, n,
                                                                        k, A, lda, ipiv, C, ldc);
}

rocblas_status rocsolver_zunmqr(rocblas_handle handle,
                                const rocblas_side side,
                                const rocblas_operation trans,
                                const rocblas_int m,
                                const rocblas_int n,
                                const rocblas_int k,
                                rocblas_double_complex* A,
                                const rocblas_int lda,
                                rocblas_double_complex* ipiv,
                                rocblas_double_complex* C,
                                const rocblas_int ldc)
{
    return rocsolver::rocsolver_ormqr_unmqr_impl<rocblas_double_complex>(handle, side, trans, m, n,
                                                                         k, A, lda, ipiv, C, ldc);
}

} // extern C
