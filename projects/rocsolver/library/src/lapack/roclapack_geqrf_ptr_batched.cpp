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

/*
 * ===========================================================================
 *    geqrf_ptr_batched is not intended for inclusion in the public API. It
 *    exists to provide a geqrf_batched method with a signature identical to
 *    the cuBLAS implementation, for use exclusively in hipBLAS.
 * ===========================================================================
 */

template <typename T>
ROCSOLVER_KERNEL void copy_array_to_ptrs(rocblas_stride n, T* const ptrs[], T* array)
{
    int i = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    int b = hipBlockIdx_y;

    if(i < n)
        ptrs[b][i] = array[i + b * n];
}

template <typename T, typename U>
rocblas_status rocsolver_geqrf_ptr_batched_impl(rocblas_handle handle,
                                                const rocblas_int m,
                                                const rocblas_int n,
                                                U A,
                                                const rocblas_int lda,
                                                U tau,
                                                const rocblas_int batch_count)
try
{
    ROCSOLVER_ENTER_TOP("geqrf_ptr_batched", "-m", m, "-n", n, "--lda", lda, "--batch_count",
                        batch_count);

    if(!handle)
        return rocblas_status_invalid_handle;

    // argument checking
    rocblas_status st = rocsolver_geqr2_geqrf_argCheck(handle, m, n, lda, A, tau, batch_count);
    if(st != rocblas_status_continue)
        return st;

    // working with unshifted arrays
    rocblas_int shiftA = 0;

    // batched execution
    rocblas_stride strideA = 0;
    rocblas_stride strideP = min(m, n);

    // this is to manage tau as a simple array ipiv
    size_t size_ipiv = sizeof(T) * strideP * batch_count;

    // select algorithm variant
    rocsolver_alg_mode geqrf_mode;
    ROCBLAS_CHECK(rocsolver_get_alg_mode(handle, rocsolver_function_geqrf, &geqrf_mode));

    if(geqrf_mode == rocsolver_alg_mode_qr_trmm)
    {
        // traditional (trmm) path: larft + larfb -- LAPACK-compatible default
        // memory workspace sizes:
        // size for constants in rocblas calls
        size_t size_scalars;
        // size of arrays of pointers (for batched cases) and re-usable workspace
        size_t size_work_workArr, size_Abyx_norms_trfact;
        size_t size_diag_tmptr, size_workArr;
        rocsolver_geqrf_getMemorySize<true, T>(m, n, batch_count, &size_scalars, &size_work_workArr,
                                               &size_Abyx_norms_trfact, &size_diag_tmptr,
                                               &size_workArr);

        if(rocblas_is_device_memory_size_query(handle))
            return rocblas_set_optimal_device_memory_size(handle, size_scalars, size_work_workArr,
                                                          size_Abyx_norms_trfact, size_diag_tmptr,
                                                          size_workArr, size_ipiv);

        void *scalars, *work_workArr, *Abyx_norms_trfact, *diag_tmptr, *workArr, *ipiv;
        rocblas_device_malloc mem(handle, size_scalars, size_work_workArr, size_Abyx_norms_trfact,
                                  size_diag_tmptr, size_workArr, size_ipiv);
        if(!mem)
            return rocblas_status_memory_error;

        scalars = mem[0];
        work_workArr = mem[1];
        Abyx_norms_trfact = mem[2];
        diag_tmptr = mem[3];
        workArr = mem[4];
        ipiv = mem[5];
        if(size_scalars > 0)
            init_scalars(handle, (T*)scalars);

        rocblas_status status = rocsolver_geqrf_template<true, false, T>(
            handle, m, n, A, shiftA, lda, strideA, (T*)ipiv, strideP, batch_count, (T*)scalars,
            work_workArr, (T*)Abyx_norms_trfact, (T*)diag_tmptr, (T**)workArr);

        // copy ipiv into tau while mem (and ipiv) is still alive
        if(size_ipiv > 0)
        {
            hipStream_t stream;
            rocblas_get_stream(handle, &stream);
            rocblas_int blocks = ceildiv(strideP, 32);
            ROCSOLVER_LAUNCH_KERNEL(copy_array_to_ptrs, dim3(blocks, batch_count), dim3(32, 1), 0,
                                    stream, strideP, tau, (T*)ipiv);
        }
        return status;
    }
    else
    {
        // inverse (trsm) path: larft_inverse + larfb_inverse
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
        rocsolver_geqrf_getMemorySize<true, false, T>(
            m, n, batch_count, &size_scalars, &size_work_workArr_work1, &size_work2, &size_work3,
            &size_work4, &size_Abyx_norms_trfact, &size_diag_tmptr, &size_workArr, &optim_mem);

        if(rocblas_is_device_memory_size_query(handle))
            return rocblas_set_optimal_device_memory_size(
                handle, size_scalars, size_work_workArr_work1, size_work2, size_work3, size_work4,
                size_Abyx_norms_trfact, size_diag_tmptr, size_workArr, size_ipiv);

        // memory workspace allocation
        void *scalars, *work_workArr_work1, *work2, *work3, *work4, *Abyx_norms_trfact, *diag_tmptr,
            *workArr, *ipiv;
        rocblas_device_malloc mem(handle, size_scalars, size_work_workArr_work1, size_work2,
                                  size_work3, size_work4, size_Abyx_norms_trfact, size_diag_tmptr,
                                  size_workArr, size_ipiv);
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
        ipiv = mem[8];
        if(size_scalars > 0)
            init_scalars(handle, (T*)scalars);

        // execution
        rocblas_status status = rocsolver_geqrf_template<true, false, T>(
            handle, m, n, A, shiftA, lda, strideA, (T*)ipiv, strideP, batch_count, (T*)scalars,
            work_workArr_work1, work2, work3, work4, (T*)Abyx_norms_trfact, (T*)diag_tmptr,
            (T**)workArr, optim_mem);

        // copy ipiv into tau while mem (and ipiv) is still alive
        if(size_ipiv > 0)
        {
            hipStream_t stream;
            rocblas_get_stream(handle, &stream);
            rocblas_int blocks = ceildiv(strideP, 32);
            ROCSOLVER_LAUNCH_KERNEL(copy_array_to_ptrs, dim3(blocks, batch_count), dim3(32, 1), 0,
                                    stream, strideP, tau, (T*)ipiv);
        }
        return status;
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

ROCSOLVER_EXPORT rocblas_status rocsolver_sgeqrf_ptr_batched(rocblas_handle handle,
                                                             const rocblas_int m,
                                                             const rocblas_int n,
                                                             float* const A[],
                                                             const rocblas_int lda,
                                                             float* const ipiv[],
                                                             const rocblas_int batch_count)
{
    return rocsolver::rocsolver_geqrf_ptr_batched_impl<float>(handle, m, n, A, lda, ipiv,
                                                              batch_count);
}

ROCSOLVER_EXPORT rocblas_status rocsolver_dgeqrf_ptr_batched(rocblas_handle handle,
                                                             const rocblas_int m,
                                                             const rocblas_int n,
                                                             double* const A[],
                                                             const rocblas_int lda,
                                                             double* const ipiv[],
                                                             const rocblas_int batch_count)
{
    return rocsolver::rocsolver_geqrf_ptr_batched_impl<double>(handle, m, n, A, lda, ipiv,
                                                               batch_count);
}

ROCSOLVER_EXPORT rocblas_status rocsolver_cgeqrf_ptr_batched(rocblas_handle handle,
                                                             const rocblas_int m,
                                                             const rocblas_int n,
                                                             rocblas_float_complex* const A[],
                                                             const rocblas_int lda,
                                                             rocblas_float_complex* const ipiv[],
                                                             const rocblas_int batch_count)
{
    return rocsolver::rocsolver_geqrf_ptr_batched_impl<rocblas_float_complex>(handle, m, n, A, lda,
                                                                              ipiv, batch_count);
}

ROCSOLVER_EXPORT rocblas_status rocsolver_zgeqrf_ptr_batched(rocblas_handle handle,
                                                             const rocblas_int m,
                                                             const rocblas_int n,
                                                             rocblas_double_complex* const A[],
                                                             const rocblas_int lda,
                                                             rocblas_double_complex* const ipiv[],
                                                             const rocblas_int batch_count)
{
    return rocsolver::rocsolver_geqrf_ptr_batched_impl<rocblas_double_complex>(handle, m, n, A, lda,
                                                                               ipiv, batch_count);
}

} // extern C
